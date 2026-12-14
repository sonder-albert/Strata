// ink_metal_codecs.metal - High-speed Apple Silicon Metal kernels for Inkling-2-Mini (.strata v1.1)
// Optimizations:
//   - Zero-stack-spill register-only S_K decoders (float4 pairs, 2-row/SG linear, 8-tok MoE micro-batching)
//   - Vectorized 64-bit uint2 SF4 nibble loads & 32-bit uint MX8 loads
//   - simdgroup_matrix 8x8 FP16/BF16 GEMM for M > 8 (prefill & c=32/64 batching)
//   - GPU-side MoE binning (ink_moe_plan -> indirect dispatch grid, zero host sync)
//   - Fused w13 + SITU(beta=4.0, lb=25.0) + w2 scatter-add across Top-8/128 experts
// 100% MIT clean-room implementation.
#include <metal_stdlib>
using namespace metal;

// ============================================================================
// 1. Lossless NVFP4 (E2M1) & FP8 (E4M3FN) & UE8M0 Register-LUT Decoders
// ============================================================================

constant float kE2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline float e4m3_to_f32(uint c) {
    const uint mag = c & 0x7Fu;
    if (mag == 0x7Fu) return 0.0f;
    const uint exp = mag >> 3;
    const uint man = mag & 7u;
    float v = (exp == 0u) ? (float(man) * (1.0f / 512.0f))
                          : as_type<float>(((exp + 120u) << 23) | (man << 20));
    return (c & 0x80u) ? -v : v;
}

static inline float ue8m0_to_f32(uint e) {
    if (e == 0u) return 5.877471754111438e-39f;
    if (e == 255u) return 0.0f;
    return as_type<float>(e << 23);
}

static inline float bf16_to_f32(ushort b) { return as_type<float>(uint(b) << 16); }

static inline float4 bf16x4_to_f32(ushort4 b) {
    return float4(as_type<float>(uint(b.x) << 16), as_type<float>(uint(b.y) << 16),
                  as_type<float>(uint(b.z) << 16), as_type<float>(uint(b.w) << 16));
}

// Exact SITU(g, u, beta=4.0, lb=25.0)
static inline float situ_act(float g, float u) {
    const float sig = 1.0f / (1.0f + exp(-g));
    const float g_act = 4.0f * tanh(clamp(g * 0.25f, -15.0f, 15.0f)) * sig;
    const float u_act = 25.0f * tanh(clamp(u * 0.04f, -15.0f, 15.0f));
    return g_act * u_act;
}

// ============================================================================
// 2. Register-Only S_K Super-Block Decoders (ZERO thread-local array spills!)
// ============================================================================

static inline constexpr int sk_sb_bytes(int F) {
    return F == 2 ? 70 : F == 3 ? 102 : F == 4 ? 134 : F == 5 ? 166 : F == 6 ? 198 : F == 8 ? 262 : 0;
}

static inline constexpr float sk_half(int F) {
    return F == 2 ? 1.5f : F == 3 ? 3.5f : F == 4 ? 7.5f : F == 5 ? 15.5f : F == 6 ? 31.5f : 0.0f;
}

static inline ushort ld16(device const uchar* p) {
    return ushort(p[0]) | (ushort(p[1]) << 8);
}

constant half4 kS2Lut[256] = {
    half4(-1.5h,-1.5h,-1.5h,-1.5h), half4(-0.5h,-1.5h,-1.5h,-1.5h), half4(0.5h,-1.5h,-1.5h,-1.5h), half4(1.5h,-1.5h,-1.5h,-1.5h),
    half4(-1.5h,-0.5h,-1.5h,-1.5h), half4(-0.5h,-0.5h,-1.5h,-1.5h), half4(0.5h,-0.5h,-1.5h,-1.5h), half4(1.5h,-0.5h,-1.5h,-1.5h),
    half4(-1.5h,0.5h,-1.5h,-1.5h), half4(-0.5h,0.5h,-1.5h,-1.5h), half4(0.5h,0.5h,-1.5h,-1.5h), half4(1.5h,0.5h,-1.5h,-1.5h),
    half4(-1.5h,1.5h,-1.5h,-1.5h), half4(-0.5h,1.5h,-1.5h,-1.5h), half4(0.5h,1.5h,-1.5h,-1.5h), half4(1.5h,1.5h,-1.5h,-1.5h),
    half4(-1.5h,-1.5h,-0.5h,-1.5h), half4(-0.5h,-1.5h,-0.5h,-1.5h), half4(0.5h,-1.5h,-0.5h,-1.5h), half4(1.5h,-1.5h,-0.5h,-1.5h),
    half4(-1.5h,-0.5h,-0.5h,-1.5h), half4(-0.5h,-0.5h,-0.5h,-1.5h), half4(0.5h,-0.5h,-0.5h,-1.5h), half4(1.5h,-0.5h,-0.5h,-1.5h),
    half4(-1.5h,0.5h,-0.5h,-1.5h), half4(-0.5h,0.5h,-0.5h,-1.5h), half4(0.5h,0.5h,-0.5h,-1.5h), half4(1.5h,0.5h,-0.5h,-1.5h),
    half4(-1.5h,1.5h,-0.5h,-1.5h), half4(-0.5h,1.5h,-0.5h,-1.5h), half4(0.5h,1.5h,-0.5h,-1.5h), half4(1.5h,1.5h,-0.5h,-1.5h),
    half4(-1.5h,-1.5h,0.5h,-1.5h), half4(-0.5h,-1.5h,0.5h,-1.5h), half4(0.5h,-1.5h,0.5h,-1.5h), half4(1.5h,-1.5h,0.5h,-1.5h),
    half4(-1.5h,-0.5h,0.5h,-1.5h), half4(-0.5h,-0.5h,0.5h,-1.5h), half4(0.5h,-0.5h,0.5h,-1.5h), half4(1.5h,-0.5h,0.5h,-1.5h),
    half4(-1.5h,0.5h,0.5h,-1.5h), half4(-0.5h,0.5h,0.5h,-1.5h), half4(0.5h,0.5h,0.5h,-1.5h), half4(1.5h,0.5h,0.5h,-1.5h),
    half4(-1.5h,1.5h,0.5h,-1.5h), half4(-0.5h,1.5h,0.5h,-1.5h), half4(0.5h,1.5h,0.5h,-1.5h), half4(1.5h,1.5h,0.5h,-1.5h),
    half4(-1.5h,-1.5h,1.5h,-1.5h), half4(-0.5h,-1.5h,1.5h,-1.5h), half4(0.5h,-1.5h,1.5h,-1.5h), half4(1.5h,-1.5h,1.5h,-1.5h),
    half4(-1.5h,-0.5h,1.5h,-1.5h), half4(-0.5h,-0.5h,1.5h,-1.5h), half4(0.5h,-0.5h,1.5h,-1.5h), half4(1.5h,-0.5h,1.5h,-1.5h),
    half4(-1.5h,0.5h,1.5h,-1.5h), half4(-0.5h,0.5h,1.5h,-1.5h), half4(0.5h,0.5h,1.5h,-1.5h), half4(1.5h,0.5h,1.5h,-1.5h),
    half4(-1.5h,1.5h,1.5h,-1.5h), half4(-0.5h,1.5h,1.5h,-1.5h), half4(0.5h,1.5h,1.5h,-1.5h), half4(1.5h,1.5h,1.5h,-1.5h),
    half4(-1.5h,-1.5h,-1.5h,-0.5h), half4(-0.5h,-1.5h,-1.5h,-0.5h), half4(0.5h,-1.5h,-1.5h,-0.5h), half4(1.5h,-1.5h,-1.5h,-0.5h),
    half4(-1.5h,-0.5h,-1.5h,-0.5h), half4(-0.5h,-0.5h,-1.5h,-0.5h), half4(0.5h,-0.5h,-1.5h,-0.5h), half4(1.5h,-0.5h,-1.5h,-0.5h),
    half4(-1.5h,0.5h,-1.5h,-0.5h), half4(-0.5h,0.5h,-1.5h,-0.5h), half4(0.5h,0.5h,-1.5h,-0.5h), half4(1.5h,0.5h,-1.5h,-0.5h),
    half4(-1.5h,1.5h,-1.5h,-0.5h), half4(-0.5h,1.5h,-1.5h,-0.5h), half4(0.5h,1.5h,-1.5h,-0.5h), half4(1.5h,1.5h,-1.5h,-0.5h),
    half4(-1.5h,-1.5h,-0.5h,-0.5h), half4(-0.5h,-1.5h,-0.5h,-0.5h), half4(0.5h,-1.5h,-0.5h,-0.5h), half4(1.5h,-1.5h,-0.5h,-0.5h),
    half4(-1.5h,-0.5h,-0.5h,-0.5h), half4(-0.5h,-0.5h,-0.5h,-0.5h), half4(0.5h,-0.5h,-0.5h,-0.5h), half4(1.5h,-0.5h,-0.5h,-0.5h),
    half4(-1.5h,0.5h,-0.5h,-0.5h), half4(-0.5h,0.5h,-0.5h,-0.5h), half4(0.5h,0.5h,-0.5h,-0.5h), half4(1.5h,0.5h,-0.5h,-0.5h),
    half4(-1.5h,1.5h,-0.5h,-0.5h), half4(-0.5h,1.5h,-0.5h,-0.5h), half4(0.5h,1.5h,-0.5h,-0.5h), half4(1.5h,1.5h,-0.5h,-0.5h),
    half4(-1.5h,-1.5h,0.5h,-0.5h), half4(-0.5h,-1.5h,0.5h,-0.5h), half4(0.5h,-1.5h,0.5h,-0.5h), half4(1.5h,-1.5h,0.5h,-0.5h),
    half4(-1.5h,-0.5h,0.5h,-0.5h), half4(-0.5h,-0.5h,0.5h,-0.5h), half4(0.5h,-0.5h,0.5h,-0.5h), half4(1.5h,-0.5h,0.5h,-0.5h),
    half4(-1.5h,0.5h,0.5h,-0.5h), half4(-0.5h,0.5h,0.5h,-0.5h), half4(0.5h,0.5h,0.5h,-0.5h), half4(1.5h,0.5h,0.5h,-0.5h),
    half4(-1.5h,1.5h,0.5h,-0.5h), half4(-0.5h,1.5h,0.5h,-0.5h), half4(0.5h,1.5h,0.5h,-0.5h), half4(1.5h,1.5h,0.5h,-0.5h),
    half4(-1.5h,-1.5h,1.5h,-0.5h), half4(-0.5h,-1.5h,1.5h,-0.5h), half4(0.5h,-1.5h,1.5h,-0.5h), half4(1.5h,-1.5h,1.5h,-0.5h),
    half4(-1.5h,-0.5h,1.5h,-0.5h), half4(-0.5h,-0.5h,1.5h,-0.5h), half4(0.5h,-0.5h,1.5h,-0.5h), half4(1.5h,-0.5h,1.5h,-0.5h),
    half4(-1.5h,0.5h,1.5h,-0.5h), half4(-0.5h,0.5h,1.5h,-0.5h), half4(0.5h,0.5h,1.5h,-0.5h), half4(1.5h,0.5h,1.5h,-0.5h),
    half4(-1.5h,1.5h,1.5h,-0.5h), half4(-0.5h,1.5h,1.5h,-0.5h), half4(0.5h,1.5h,1.5h,-0.5h), half4(1.5h,1.5h,1.5h,-0.5h),
    half4(-1.5h,-1.5h,-1.5h,0.5h), half4(-0.5h,-1.5h,-1.5h,0.5h), half4(0.5h,-1.5h,-1.5h,0.5h), half4(1.5h,-1.5h,-1.5h,0.5h),
    half4(-1.5h,-0.5h,-1.5h,0.5h), half4(-0.5h,-0.5h,-1.5h,0.5h), half4(0.5h,-0.5h,-1.5h,0.5h), half4(1.5h,-0.5h,-1.5h,0.5h),
    half4(-1.5h,0.5h,-1.5h,0.5h), half4(-0.5h,0.5h,-1.5h,0.5h), half4(0.5h,0.5h,-1.5h,0.5h), half4(1.5h,0.5h,-1.5h,0.5h),
    half4(-1.5h,1.5h,-1.5h,0.5h), half4(-0.5h,1.5h,-1.5h,0.5h), half4(0.5h,1.5h,-1.5h,0.5h), half4(1.5h,1.5h,-1.5h,0.5h),
    half4(-1.5h,-1.5h,-0.5h,0.5h), half4(-0.5h,-1.5h,-0.5h,0.5h), half4(0.5h,-1.5h,-0.5h,0.5h), half4(1.5h,-1.5h,-0.5h,0.5h),
    half4(-1.5h,-0.5h,-0.5h,0.5h), half4(-0.5h,-0.5h,-0.5h,0.5h), half4(0.5h,-0.5h,-0.5h,0.5h), half4(1.5h,-0.5h,-0.5h,0.5h),
    half4(-1.5h,0.5h,-0.5h,0.5h), half4(-0.5h,0.5h,-0.5h,0.5h), half4(0.5h,0.5h,-0.5h,0.5h), half4(1.5h,0.5h,-0.5h,0.5h),
    half4(-1.5h,1.5h,-0.5h,0.5h), half4(-0.5h,1.5h,-0.5h,0.5h), half4(0.5h,1.5h,-0.5h,0.5h), half4(1.5h,1.5h,-0.5h,0.5h),
    half4(-1.5h,-1.5h,0.5h,0.5h), half4(-0.5h,-1.5h,0.5h,0.5h), half4(0.5h,-1.5h,0.5h,0.5h), half4(1.5h,-1.5h,0.5h,0.5h),
    half4(-1.5h,-0.5h,0.5h,0.5h), half4(-0.5h,-0.5h,0.5h,0.5h), half4(0.5h,-0.5h,0.5h,0.5h), half4(1.5h,-0.5h,0.5h,0.5h),
    half4(-1.5h,0.5h,0.5h,0.5h), half4(-0.5h,0.5h,0.5h,0.5h), half4(0.5h,0.5h,0.5h,0.5h), half4(1.5h,0.5h,0.5h,0.5h),
    half4(-1.5h,1.5h,0.5h,0.5h), half4(-0.5h,1.5h,0.5h,0.5h), half4(0.5h,1.5h,0.5h,0.5h), half4(1.5h,1.5h,0.5h,0.5h),
    half4(-1.5h,-1.5h,1.5h,0.5h), half4(-0.5h,-1.5h,1.5h,0.5h), half4(0.5h,-1.5h,1.5h,0.5h), half4(1.5h,-1.5h,1.5h,0.5h),
    half4(-1.5h,-0.5h,1.5h,0.5h), half4(-0.5h,-0.5h,1.5h,0.5h), half4(0.5h,-0.5h,1.5h,0.5h), half4(1.5h,-0.5h,1.5h,0.5h),
    half4(-1.5h,0.5h,1.5h,0.5h), half4(-0.5h,0.5h,1.5h,0.5h), half4(0.5h,0.5h,1.5h,0.5h), half4(1.5h,0.5h,1.5h,0.5h),
    half4(-1.5h,1.5h,1.5h,0.5h), half4(-0.5h,1.5h,1.5h,0.5h), half4(0.5h,1.5h,1.5h,0.5h), half4(1.5h,1.5h,1.5h,0.5h),
    half4(-1.5h,-1.5h,-1.5h,1.5h), half4(-0.5h,-1.5h,-1.5h,1.5h), half4(0.5h,-1.5h,-1.5h,1.5h), half4(1.5h,-1.5h,-1.5h,1.5h),
    half4(-1.5h,-0.5h,-1.5h,1.5h), half4(-0.5h,-0.5h,-1.5h,1.5h), half4(0.5h,-0.5h,-1.5h,1.5h), half4(1.5h,-0.5h,-1.5h,1.5h),
    half4(-1.5h,0.5h,-1.5h,1.5h), half4(-0.5h,0.5h,-1.5h,1.5h), half4(0.5h,0.5h,-1.5h,1.5h), half4(1.5h,0.5h,-1.5h,1.5h),
    half4(-1.5h,1.5h,-1.5h,1.5h), half4(-0.5h,1.5h,-1.5h,1.5h), half4(0.5h,1.5h,-1.5h,1.5h), half4(1.5h,1.5h,-1.5h,1.5h),
    half4(-1.5h,-1.5h,-0.5h,1.5h), half4(-0.5h,-1.5h,-0.5h,1.5h), half4(0.5h,-1.5h,-0.5h,1.5h), half4(1.5h,-1.5h,-0.5h,1.5h),
    half4(-1.5h,-0.5h,-0.5h,1.5h), half4(-0.5h,-0.5h,-0.5h,1.5h), half4(0.5h,-0.5h,-0.5h,1.5h), half4(1.5h,-0.5h,-0.5h,1.5h),
    half4(-1.5h,0.5h,-0.5h,1.5h), half4(-0.5h,0.5h,-0.5h,1.5h), half4(0.5h,0.5h,-0.5h,1.5h), half4(1.5h,0.5h,-0.5h,1.5h),
    half4(-1.5h,1.5h,-0.5h,1.5h), half4(-0.5h,1.5h,-0.5h,1.5h), half4(0.5h,1.5h,-0.5h,1.5h), half4(1.5h,1.5h,-0.5h,1.5h),
    half4(-1.5h,-1.5h,0.5h,1.5h), half4(-0.5h,-1.5h,0.5h,1.5h), half4(0.5h,-1.5h,0.5h,1.5h), half4(1.5h,-1.5h,0.5h,1.5h),
    half4(-1.5h,-0.5h,0.5h,1.5h), half4(-0.5h,-0.5h,0.5h,1.5h), half4(0.5h,-0.5h,0.5h,1.5h), half4(1.5h,-0.5h,0.5h,1.5h),
    half4(-1.5h,0.5h,0.5h,1.5h), half4(-0.5h,0.5h,0.5h,1.5h), half4(0.5h,0.5h,0.5h,1.5h), half4(1.5h,0.5h,0.5h,1.5h),
    half4(-1.5h,1.5h,0.5h,1.5h), half4(-0.5h,1.5h,0.5h,1.5h), half4(0.5h,1.5h,0.5h,1.5h), half4(1.5h,1.5h,0.5h,1.5h),
    half4(-1.5h,-1.5h,1.5h,1.5h), half4(-0.5h,-1.5h,1.5h,1.5h), half4(0.5h,-1.5h,1.5h,1.5h), half4(1.5h,-1.5h,1.5h,1.5h),
    half4(-1.5h,-0.5h,1.5h,1.5h), half4(-0.5h,-0.5h,1.5h,1.5h), half4(0.5h,-0.5h,1.5h,1.5h), half4(1.5h,-0.5h,1.5h,1.5h),
    half4(-1.5h,0.5h,1.5h,1.5h), half4(-0.5h,0.5h,1.5h,1.5h), half4(0.5h,0.5h,1.5h,1.5h), half4(1.5h,0.5h,1.5h,1.5h),
    half4(-1.5h,1.5h,1.5h,1.5h), half4(-0.5h,1.5h,1.5h,1.5h), half4(0.5h,1.5h,1.5h,1.5h), half4(1.5h,1.5h,1.5h,1.5h),
};
constant half4 kS3Hi[16] = {
    half4(-2.0h,-2.0h,-2.0h,-2.0h), half4(2.0h,-2.0h,-2.0h,-2.0h), half4(-2.0h,2.0h,-2.0h,-2.0h), half4(2.0h,2.0h,-2.0h,-2.0h),
    half4(-2.0h,-2.0h,2.0h,-2.0h), half4(2.0h,-2.0h,2.0h,-2.0h), half4(-2.0h,2.0h,2.0h,-2.0h), half4(2.0h,2.0h,2.0h,-2.0h),
    half4(-2.0h,-2.0h,-2.0h,2.0h), half4(2.0h,-2.0h,-2.0h,2.0h), half4(-2.0h,2.0h,-2.0h,2.0h), half4(2.0h,2.0h,-2.0h,2.0h),
    half4(-2.0h,-2.0h,2.0h,2.0h), half4(2.0h,-2.0h,2.0h,2.0h), half4(-2.0h,2.0h,2.0h,2.0h), half4(2.0h,2.0h,2.0h,2.0h),
};
constant half2 kS4Lut[256] = {
    half2(-7.5h,-7.5h), half2(-6.5h,-7.5h), half2(-5.5h,-7.5h), half2(-4.5h,-7.5h), half2(-3.5h,-7.5h), half2(-2.5h,-7.5h), half2(-1.5h,-7.5h), half2(-0.5h,-7.5h),
    half2(0.5h,-7.5h), half2(1.5h,-7.5h), half2(2.5h,-7.5h), half2(3.5h,-7.5h), half2(4.5h,-7.5h), half2(5.5h,-7.5h), half2(6.5h,-7.5h), half2(7.5h,-7.5h),
    half2(-7.5h,-6.5h), half2(-6.5h,-6.5h), half2(-5.5h,-6.5h), half2(-4.5h,-6.5h), half2(-3.5h,-6.5h), half2(-2.5h,-6.5h), half2(-1.5h,-6.5h), half2(-0.5h,-6.5h),
    half2(0.5h,-6.5h), half2(1.5h,-6.5h), half2(2.5h,-6.5h), half2(3.5h,-6.5h), half2(4.5h,-6.5h), half2(5.5h,-6.5h), half2(6.5h,-6.5h), half2(7.5h,-6.5h),
    half2(-7.5h,-5.5h), half2(-6.5h,-5.5h), half2(-5.5h,-5.5h), half2(-4.5h,-5.5h), half2(-3.5h,-5.5h), half2(-2.5h,-5.5h), half2(-1.5h,-5.5h), half2(-0.5h,-5.5h),
    half2(0.5h,-5.5h), half2(1.5h,-5.5h), half2(2.5h,-5.5h), half2(3.5h,-5.5h), half2(4.5h,-5.5h), half2(5.5h,-5.5h), half2(6.5h,-5.5h), half2(7.5h,-5.5h),
    half2(-7.5h,-4.5h), half2(-6.5h,-4.5h), half2(-5.5h,-4.5h), half2(-4.5h,-4.5h), half2(-3.5h,-4.5h), half2(-2.5h,-4.5h), half2(-1.5h,-4.5h), half2(-0.5h,-4.5h),
    half2(0.5h,-4.5h), half2(1.5h,-4.5h), half2(2.5h,-4.5h), half2(3.5h,-4.5h), half2(4.5h,-4.5h), half2(5.5h,-4.5h), half2(6.5h,-4.5h), half2(7.5h,-4.5h),
    half2(-7.5h,-3.5h), half2(-6.5h,-3.5h), half2(-5.5h,-3.5h), half2(-4.5h,-3.5h), half2(-3.5h,-3.5h), half2(-2.5h,-3.5h), half2(-1.5h,-3.5h), half2(-0.5h,-3.5h),
    half2(0.5h,-3.5h), half2(1.5h,-3.5h), half2(2.5h,-3.5h), half2(3.5h,-3.5h), half2(4.5h,-3.5h), half2(5.5h,-3.5h), half2(6.5h,-3.5h), half2(7.5h,-3.5h),
    half2(-7.5h,-2.5h), half2(-6.5h,-2.5h), half2(-5.5h,-2.5h), half2(-4.5h,-2.5h), half2(-3.5h,-2.5h), half2(-2.5h,-2.5h), half2(-1.5h,-2.5h), half2(-0.5h,-2.5h),
    half2(0.5h,-2.5h), half2(1.5h,-2.5h), half2(2.5h,-2.5h), half2(3.5h,-2.5h), half2(4.5h,-2.5h), half2(5.5h,-2.5h), half2(6.5h,-2.5h), half2(7.5h,-2.5h),
    half2(-7.5h,-1.5h), half2(-6.5h,-1.5h), half2(-5.5h,-1.5h), half2(-4.5h,-1.5h), half2(-3.5h,-1.5h), half2(-2.5h,-1.5h), half2(-1.5h,-1.5h), half2(-0.5h,-1.5h),
    half2(0.5h,-1.5h), half2(1.5h,-1.5h), half2(2.5h,-1.5h), half2(3.5h,-1.5h), half2(4.5h,-1.5h), half2(5.5h,-1.5h), half2(6.5h,-1.5h), half2(7.5h,-1.5h),
    half2(-7.5h,-0.5h), half2(-6.5h,-0.5h), half2(-5.5h,-0.5h), half2(-4.5h,-0.5h), half2(-3.5h,-0.5h), half2(-2.5h,-0.5h), half2(-1.5h,-0.5h), half2(-0.5h,-0.5h),
    half2(0.5h,-0.5h), half2(1.5h,-0.5h), half2(2.5h,-0.5h), half2(3.5h,-0.5h), half2(4.5h,-0.5h), half2(5.5h,-0.5h), half2(6.5h,-0.5h), half2(7.5h,-0.5h),
    half2(-7.5h,0.5h), half2(-6.5h,0.5h), half2(-5.5h,0.5h), half2(-4.5h,0.5h), half2(-3.5h,0.5h), half2(-2.5h,0.5h), half2(-1.5h,0.5h), half2(-0.5h,0.5h),
    half2(0.5h,0.5h), half2(1.5h,0.5h), half2(2.5h,0.5h), half2(3.5h,0.5h), half2(4.5h,0.5h), half2(5.5h,0.5h), half2(6.5h,0.5h), half2(7.5h,0.5h),
    half2(-7.5h,1.5h), half2(-6.5h,1.5h), half2(-5.5h,1.5h), half2(-4.5h,1.5h), half2(-3.5h,1.5h), half2(-2.5h,1.5h), half2(-1.5h,1.5h), half2(-0.5h,1.5h),
    half2(0.5h,1.5h), half2(1.5h,1.5h), half2(2.5h,1.5h), half2(3.5h,1.5h), half2(4.5h,1.5h), half2(5.5h,1.5h), half2(6.5h,1.5h), half2(7.5h,1.5h),
    half2(-7.5h,2.5h), half2(-6.5h,2.5h), half2(-5.5h,2.5h), half2(-4.5h,2.5h), half2(-3.5h,2.5h), half2(-2.5h,2.5h), half2(-1.5h,2.5h), half2(-0.5h,2.5h),
    half2(0.5h,2.5h), half2(1.5h,2.5h), half2(2.5h,2.5h), half2(3.5h,2.5h), half2(4.5h,2.5h), half2(5.5h,2.5h), half2(6.5h,2.5h), half2(7.5h,2.5h),
    half2(-7.5h,3.5h), half2(-6.5h,3.5h), half2(-5.5h,3.5h), half2(-4.5h,3.5h), half2(-3.5h,3.5h), half2(-2.5h,3.5h), half2(-1.5h,3.5h), half2(-0.5h,3.5h),
    half2(0.5h,3.5h), half2(1.5h,3.5h), half2(2.5h,3.5h), half2(3.5h,3.5h), half2(4.5h,3.5h), half2(5.5h,3.5h), half2(6.5h,3.5h), half2(7.5h,3.5h),
    half2(-7.5h,4.5h), half2(-6.5h,4.5h), half2(-5.5h,4.5h), half2(-4.5h,4.5h), half2(-3.5h,4.5h), half2(-2.5h,4.5h), half2(-1.5h,4.5h), half2(-0.5h,4.5h),
    half2(0.5h,4.5h), half2(1.5h,4.5h), half2(2.5h,4.5h), half2(3.5h,4.5h), half2(4.5h,4.5h), half2(5.5h,4.5h), half2(6.5h,4.5h), half2(7.5h,4.5h),
    half2(-7.5h,5.5h), half2(-6.5h,5.5h), half2(-5.5h,5.5h), half2(-4.5h,5.5h), half2(-3.5h,5.5h), half2(-2.5h,5.5h), half2(-1.5h,5.5h), half2(-0.5h,5.5h),
    half2(0.5h,5.5h), half2(1.5h,5.5h), half2(2.5h,5.5h), half2(3.5h,5.5h), half2(4.5h,5.5h), half2(5.5h,5.5h), half2(6.5h,5.5h), half2(7.5h,5.5h),
    half2(-7.5h,6.5h), half2(-6.5h,6.5h), half2(-5.5h,6.5h), half2(-4.5h,6.5h), half2(-3.5h,6.5h), half2(-2.5h,6.5h), half2(-1.5h,6.5h), half2(-0.5h,6.5h),
    half2(0.5h,6.5h), half2(1.5h,6.5h), half2(2.5h,6.5h), half2(3.5h,6.5h), half2(4.5h,6.5h), half2(5.5h,6.5h), half2(6.5h,6.5h), half2(7.5h,6.5h),
    half2(-7.5h,7.5h), half2(-6.5h,7.5h), half2(-5.5h,7.5h), half2(-4.5h,7.5h), half2(-3.5h,7.5h), half2(-2.5h,7.5h), half2(-1.5h,7.5h), half2(-0.5h,7.5h),
    half2(0.5h,7.5h), half2(1.5h,7.5h), half2(2.5h,7.5h), half2(3.5h,7.5h), half2(4.5h,7.5h), half2(5.5h,7.5h), half2(6.5h,7.5h), half2(7.5h,7.5h),
};
constant half4 kS5Hi[16] = {
    half4(-8.0h,-8.0h,-8.0h,-8.0h), half4(8.0h,-8.0h,-8.0h,-8.0h), half4(-8.0h,8.0h,-8.0h,-8.0h), half4(8.0h,8.0h,-8.0h,-8.0h),
    half4(-8.0h,-8.0h,8.0h,-8.0h), half4(8.0h,-8.0h,8.0h,-8.0h), half4(-8.0h,8.0h,8.0h,-8.0h), half4(8.0h,8.0h,8.0h,-8.0h),
    half4(-8.0h,-8.0h,-8.0h,8.0h), half4(8.0h,-8.0h,-8.0h,8.0h), half4(-8.0h,8.0h,-8.0h,8.0h), half4(8.0h,8.0h,-8.0h,8.0h),
    half4(-8.0h,-8.0h,8.0h,8.0h), half4(8.0h,-8.0h,8.0h,8.0h), half4(-8.0h,8.0h,8.0h,8.0h), half4(8.0h,8.0h,8.0h,8.0h),
};

// Constant-cache LUT S_K decoder (3.25 KB total -> 10-15x fewer ALU ops on S2_K..S6_K!)
template <int F>
static inline void sk_w8(device const uchar* pl, int j, thread float4& w0, thread float4& w1) {
    if (F == 2) {
        device const uchar* p = pl + (j >> 2);
        w0 = float4(kS2Lut[p[0]]);
        w1 = float4(kS2Lut[p[1]]);
    } else if (F == 3) {
        device const uchar* p = pl + (j >> 2);
        device const uchar* hp = pl + 64;
        const uint h = uint(hp[j >> 3]);
        w0 = float4(kS2Lut[p[0]] + kS3Hi[h & 15u]);
        w1 = float4(kS2Lut[p[1]] + kS3Hi[h >> 4]);
    } else if (F == 4) {
        device const uchar* p = pl + (j >> 1);
        w0 = float4(half4(kS4Lut[p[0]], kS4Lut[p[1]]));
        w1 = float4(half4(kS4Lut[p[2]], kS4Lut[p[3]]));
    } else if (F == 5) {
        device const uchar* p = pl + (j >> 1);
        device const uchar* hp = pl + 128;
        const uint h = uint(hp[j >> 3]);
        w0 = float4(half4(kS4Lut[p[0]], kS4Lut[p[1]]) + kS5Hi[h & 15u]);
        w1 = float4(half4(kS4Lut[p[2]], kS4Lut[p[3]]) + kS5Hi[h >> 4]);
    } else if (F == 6) {
        device const uchar* p = pl + (j >> 1);
        device const uchar* hp = pl + 128 + (j >> 2);
        w0 = float4(fma(kS2Lut[hp[0]], half4(16.0h), half4(kS4Lut[p[0]], kS4Lut[p[1]])));
        w1 = float4(fma(kS2Lut[hp[1]], half4(16.0h), half4(kS4Lut[p[2]], kS4Lut[p[3]])));
    } else {
        device const char* qp = (device const char*)(pl + j);
        w0 = float4(float(qp[0]), float(qp[1]), float(qp[2]), float(qp[3]));
        w1 = float4(float(qp[4]), float(qp[5]), float(qp[6]), float(qp[7]));
    }
}

// ============================================================================
// 3. Dense Trunk & DSpark Linear Kernels (BF16, Q8_ROW, F32, S_K)
// ============================================================================

// --- BF16 GEMV for M==1 (32 rows/TG = 4 rows/SG, vectorized 16-byte ushort4x2 loads for peak M5 Max BW!)
kernel void ink_linear_bf16_mv1(
    device const ushort* W [[buffer(0)]],
    device const float* X  [[buffer(1)]],
    device float* Y        [[buffer(2)]],
    constant int& N        [[buffer(3)]],
    constant int& K        [[buffer(4)]],
    constant int& M        [[buffer(5)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    (void)M;
    const uint sg = tid >> 5, lane = tid & 31;
    const int row0 = int(tg) * 32 + int(sg) * 4;
    if (row0 >= N) return;
    const bool h1 = (row0 + 1) < N, h2 = (row0 + 2) < N, h3 = (row0 + 3) < N;
    const int K8 = K >> 3;
    device const ushort4* w0p = (device const ushort4*)(W + (size_t)row0 * K);
    device const ushort4* w1p = (device const ushort4*)(W + (size_t)(row0 + (h1 ? 1 : 0)) * K);
    device const ushort4* w2p = (device const ushort4*)(W + (size_t)(row0 + (h2 ? 2 : 0)) * K);
    device const ushort4* w3p = (device const ushort4*)(W + (size_t)(row0 + (h3 ? 3 : 0)) * K);
    device const float4* xp = (device const float4*)X;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int k = int(lane); k < K8; k += 32) {
        const int k2 = k * 2;
        const float4 x0 = xp[k2], x1 = xp[k2 + 1];
        a0 += dot(bf16x4_to_f32(w0p[k2]), x0) + dot(bf16x4_to_f32(w0p[k2 + 1]), x1);
        if (h1) a1 += dot(bf16x4_to_f32(w1p[k2]), x0) + dot(bf16x4_to_f32(w1p[k2 + 1]), x1);
        if (h2) a2 += dot(bf16x4_to_f32(w2p[k2]), x0) + dot(bf16x4_to_f32(w2p[k2 + 1]), x1);
        if (h3) a3 += dot(bf16x4_to_f32(w3p[k2]), x0) + dot(bf16x4_to_f32(w3p[k2 + 1]), x1);
    }
    if ((K & 4) != 0 && lane == 0) {
        const int k2 = K8 * 2;
        const float4 x0 = xp[k2];
        a0 += dot(bf16x4_to_f32(w0p[k2]), x0);
        if (h1) a1 += dot(bf16x4_to_f32(w1p[k2]), x0);
        if (h2) a2 += dot(bf16x4_to_f32(w2p[k2]), x0);
        if (h3) a3 += dot(bf16x4_to_f32(w3p[k2]), x0);
    }
    const float v0 = simd_sum(a0); if (lane == 0) Y[row0] = v0;
    if (h1) { const float v1 = simd_sum(a1); if (lane == 0) Y[row0 + 1] = v1; }
    if (h2) { const float v2 = simd_sum(a2); if (lane == 0) Y[row0 + 2] = v2; }
    if (h3) { const float v3 = simd_sum(a3); if (lane == 0) Y[row0 + 3] = v3; }
}

// --- BF16 simdgroup_matrix 8x64 GEMM for M=2..8 (ZERO M-waste for DSpark M=8 verify & draft!)
kernel void ink_linear_bf16_mm8(
    device const ushort* W [[buffer(0)]],
    device const float* X  [[buffer(1)]],
    device float* Y        [[buffer(2)]],
    constant int& N        [[buffer(3)]],
    constant int& K        [[buffer(4)]],
    constant int& M        [[buffer(5)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half sA[8 * 32];
    threadgroup half sB[64 * 32];
    const int n0 = int(tg) * 64;
    if (n0 >= N) return;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int k0 = 0; k0 < K; k0 += 32) {
        const int ar = int(tid >> 5), ac = int(tid & 31u);
        sA[tid] = (ar < M && k0 + ac < K) ? half(X[(size_t)ar * K + k0 + ac]) : half(0.0h);
        for (uint idx = tid * 4; idx < 64 * 32; idx += 256 * 4) {
            const int r = int(idx >> 5), c = int(idx & 31u), gn = n0 + r;
            if (gn < N && k0 + c + 3 < K)
                *((threadgroup half4*)(sB + r * 32 + c)) = half4(bf16x4_to_f32(*((device const ushort4*)(W + (size_t)gn * K + k0 + c))));
            else
                for (int u = 0; u < 4; ++u) sB[r * 32 + c + u] = (gn < N && k0 + c + u < K) ? half(bf16_to_f32(W[(size_t)gn * K + k0 + c + u])) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 4; ++kk) {
            simdgroup_half8x8 a0, b0;
            simdgroup_load(a0, sA + kk * 8, 32);
            simdgroup_load(b0, sB + (int(sg) * 8) * 32 + kk * 8, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a0, b0, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint qid = lane >> 2;
    const int gm = int((qid & 4u) + ((lane >> 1) & 3u));
    const int gn = n0 + int(sg) * 8 + int((qid & 2u) * 2u + (lane & 1u) * 2u);
    if (gm < M) {
        if (gn < N) Y[(size_t)gm * N + gn] = acc.thread_elements()[0];
        if (gn + 1 < N) Y[(size_t)gm * N + gn + 1] = acc.thread_elements()[1];
    }
}

// --- BF16 GEMV for M=1..8 (single DRAM weight pass, ZERO barriers, exact FP32 activations!)
kernel void ink_linear_bf16_mv(
    device const ushort* W [[buffer(0)]],
    device const float* X  [[buffer(1)]],
    device float* Y        [[buffer(2)]],
    constant int& N        [[buffer(3)]],
    constant int& K        [[buffer(4)]],
    constant int& M        [[buffer(5)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5, lane = tid & 31;
    const int row0 = int(tg) * 16 + int(sg) * 2;
    if (row0 >= N) return;
    const bool has1 = (row0 + 1) < N;
    const int K4 = K >> 2;
    device const ushort4* w0p = (device const ushort4*)(W + (size_t)row0 * K);
    device const ushort4* w1p = (device const ushort4*)(W + (size_t)(row0 + (has1 ? 1 : 0)) * K);

    if (M == 1) {
        float a0 = 0.0f, a1 = 0.0f;
        device const float4* xp = (device const float4*)X;
        for (int k = int(lane); k < K4; k += 32) {
            const float4 xv = xp[k];
            a0 += dot(bf16x4_to_f32(w0p[k]), xv);
            if (has1) a1 += dot(bf16x4_to_f32(w1p[k]), xv);
        }
        const float v0 = simd_sum(a0);
        if (lane == 0) Y[row0] = v0;
        if (has1) {
            const float v1 = simd_sum(a1);
            if (lane == 0) Y[row0 + 1] = v1;
        }
        return;
    }

    if (M <= 8) {
        float a0[8] = {0,0,0,0,0,0,0,0}, a1[8] = {0,0,0,0,0,0,0,0};
        for (int k = int(lane); k < K4; k += 32) {
            const float4 w0 = bf16x4_to_f32(w0p[k]);
            const float4 w1 = has1 ? bf16x4_to_f32(w1p[k]) : float4(0.f);
            for (int i = 0; i < M; ++i) {
                const float4 xv = ((device const float4*)(X + (size_t)i * K))[k];
                a0[i] += dot(w0, xv);
                if (has1) a1[i] += dot(w1, xv);
            }
        }
        for (int i = 0; i < M; ++i) {
            const float v0 = simd_sum(a0[i]);
            if (lane == 0) Y[(size_t)i * N + row0] = v0;
            if (has1) {
                const float v1 = simd_sum(a1[i]);
                if (lane == 0) Y[(size_t)i * N + row0 + 1] = v1;
            }
        }
        return;
    }

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mm = min(4, M - m0);
        float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0};
        for (int k = int(lane); k < K4; k += 32) {
            const float4 w0 = bf16x4_to_f32(w0p[k]);
            const float4 w1 = has1 ? bf16x4_to_f32(w1p[k]) : float4(0.f);
            for (int i = 0; i < mm; ++i) {
                const float4 xv = ((device const float4*)(X + (size_t)(m0 + i) * K))[k];
                a0[i] += dot(w0, xv);
                if (has1) a1[i] += dot(w1, xv);
            }
        }
        for (int i = 0; i < mm; ++i) {
            const float v0 = simd_sum(a0[i]);
            if (lane == 0) Y[(size_t)(m0 + i) * N + row0] = v0;
            if (has1) {
                const float v1 = simd_sum(a1[i]);
                if (lane == 0) Y[(size_t)(m0 + i) * N + row0 + 1] = v1;
            }
        }
    }
}

// --- BF16 simdgroup_matrix 8x8 GEMM for M > 8 (BM=64, BN=64, BK=32, 8 SGs = 256 threads -> 2x W reuse!)
kernel void ink_linear_bf16_mm(
    device const ushort* W [[buffer(0)]],
    device const float* X  [[buffer(1)]],
    device float* Y        [[buffer(2)]],
    constant int& N        [[buffer(3)]],
    constant int& K        [[buffer(4)]],
    constant int& M        [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half sA[64 * 32];
    threadgroup half sB[64 * 32];
    const int m0 = int(tgp.y) * 64;
    const int n0 = int(tgp.x) * 64;
    if (m0 >= M || n0 >= N) return;

    const int sgm = int(sg >> 2), sgn = int(sg & 3u);
    simdgroup_float8x8 acc[4][2];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < K; k0 += 32) {
        for (uint idx = tid * 4; idx < 64 * 32; idx += 256 * 4) {
            const int r = int(idx >> 5), c = int(idx & 31u), gm = m0 + r;
            if (gm < M && k0 + c + 3 < K) {
                *((threadgroup half4*)(sA + r * 32 + c)) = half4(*((device const float4*)(X + (size_t)gm * K + k0 + c)));
            } else {
                for (int u = 0; u < 4; ++u)
                    sA[r * 32 + c + u] = (gm < M && k0 + c + u < K) ? half(X[(size_t)gm * K + k0 + c + u]) : half(0.0h);
            }
        }
        for (uint idx = tid * 4; idx < 64 * 32; idx += 256 * 4) {
            const int r = int(idx >> 5), c = int(idx & 31u), gn = n0 + r;
            if (gn < N && k0 + c + 3 < K) {
                *((threadgroup half4*)(sB + r * 32 + c)) = half4(bf16x4_to_f32(*((device const ushort4*)(W + (size_t)gn * K + k0 + c))));
            } else {
                for (int u = 0; u < 4; ++u)
                    sB[r * 32 + c + u] = (gn < N && k0 + c + u < K) ? half(bf16_to_f32(W[(size_t)gn * K + k0 + c + u])) : half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 4; ++kk) {
            simdgroup_half8x8 a0, a1, a2, a3, b0, b1;
            simdgroup_load(a0, sA + (sgm * 32 + 0) * 32 + kk * 8, 32);
            simdgroup_load(a1, sA + (sgm * 32 + 8) * 32 + kk * 8, 32);
            simdgroup_load(a2, sA + (sgm * 32 + 16) * 32 + kk * 8, 32);
            simdgroup_load(a3, sA + (sgm * 32 + 24) * 32 + kk * 8, 32);
            simdgroup_load(b0, sB + (sgn * 16 + 0) * 32 + kk * 8, 32, ulong2(0, 0), true);
            simdgroup_load(b1, sB + (sgn * 16 + 8) * 32 + kk * 8, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
            simdgroup_multiply_accumulate(acc[2][0], a2, b0, acc[2][0]);
            simdgroup_multiply_accumulate(acc[2][1], a2, b1, acc[2][1]);
            simdgroup_multiply_accumulate(acc[3][0], a3, b0, acc[3][0]);
            simdgroup_multiply_accumulate(acc[3][1], a3, b1, acc[3][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    for (int i = 0; i < 4; ++i) {
        const int gm = m0 + sgm * 32 + i * 8 + int(fm);
        if (gm < M) {
            for (int j = 0; j < 2; ++j) {
                const int gn = n0 + sgn * 16 + j * 8 + int(fn);
                if (gn < N) Y[(size_t)gm * N + gn] = acc[i][j].thread_elements()[0];
                if (gn + 1 < N) Y[(size_t)gm * N + gn + 1] = acc[i][j].thread_elements()[1];
            }
        }
    }
}

// --- Q8_ROW GEMV for M==1 (32 rows/TG = 4 rows/SG, vectorized 16-byte char4x4 loads!)
kernel void ink_linear_q8row_mv1(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant int& N       [[buffer(3)]],
    constant int& K       [[buffer(4)]],
    constant int& M       [[buffer(5)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    (void)M;
    const uint sg = tid >> 5, lane = tid & 31;
    const int row0 = int(tg) * 32 + int(sg) * 4;
    if (row0 >= N) return;
    const bool h1 = (row0 + 1) < N, h2 = (row0 + 2) < N, h3 = (row0 + 3) < N;
    device const float* scales = (device const float*)W;
    const float sc0 = scales[row0], sc1 = h1 ? scales[row0 + 1] : 0.0f;
    const float sc2 = h2 ? scales[row0 + 2] : 0.0f, sc3 = h3 ? scales[row0 + 3] : 0.0f;
    device const uchar* qbase = W + (size_t)N * 4;
    device const char4* q0p = (device const char4*)(qbase + (size_t)row0 * K);
    device const char4* q1p = (device const char4*)(qbase + (size_t)(row0 + (h1 ? 1 : 0)) * K);
    device const char4* q2p = (device const char4*)(qbase + (size_t)(row0 + (h2 ? 2 : 0)) * K);
    device const char4* q3p = (device const char4*)(qbase + (size_t)(row0 + (h3 ? 3 : 0)) * K);
    device const float4* xp = (device const float4*)X;
    const int K16 = K >> 4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int k = int(lane); k < K16; k += 32) {
        const int k4 = k * 4;
        const float4 x0 = xp[k4], x1 = xp[k4 + 1], x2 = xp[k4 + 2], x3 = xp[k4 + 3];
        a0 += dot(float4(q0p[k4]), x0) + dot(float4(q0p[k4 + 1]), x1) + dot(float4(q0p[k4 + 2]), x2) + dot(float4(q0p[k4 + 3]), x3);
        if (h1) a1 += dot(float4(q1p[k4]), x0) + dot(float4(q1p[k4 + 1]), x1) + dot(float4(q1p[k4 + 2]), x2) + dot(float4(q1p[k4 + 3]), x3);
        if (h2) a2 += dot(float4(q2p[k4]), x0) + dot(float4(q2p[k4 + 1]), x1) + dot(float4(q2p[k4 + 2]), x2) + dot(float4(q2p[k4 + 3]), x3);
        if (h3) a3 += dot(float4(q3p[k4]), x0) + dot(float4(q3p[k4 + 1]), x1) + dot(float4(q3p[k4 + 2]), x2) + dot(float4(q3p[k4 + 3]), x3);
    }
    const float v0 = simd_sum(a0) * sc0; if (lane == 0) Y[row0] = v0;
    if (h1) { const float v1 = simd_sum(a1) * sc1; if (lane == 0) Y[row0 + 1] = v1; }
    if (h2) { const float v2 = simd_sum(a2) * sc2; if (lane == 0) Y[row0 + 2] = v2; }
    if (h3) { const float v3 = simd_sum(a3) * sc3; if (lane == 0) Y[row0 + 3] = v3; }
}

// --- Q8_ROW M=1 GEMV with explicit load batching for higher memory-level parallelism.
// Identical math to ink_linear_q8row_mv1 (same accumulation tree) but issues ALL weight
// loads for two stride-rounds before any dots, doubling in-flight memory per lane.
// INK_Q8WIDE experiment: if this is faster, DRAM latency exposure is real; if not,
// the compiler was already batching loads and the bottleneck is elsewhere.
kernel void ink_linear_q8row_mv1_wide(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant int& N       [[buffer(3)]],
    constant int& K       [[buffer(4)]],
    constant int& M       [[buffer(5)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    (void)M;
    const uint sg = tid >> 5, lane = tid & 31;
    const int row0 = int(tg) * 32 + int(sg) * 4;
    if (row0 >= N) return;
    const bool h1 = (row0 + 1) < N, h2 = (row0 + 2) < N, h3 = (row0 + 3) < N;
    device const float* scales = (device const float*)W;
    const float sc0 = scales[row0], sc1 = h1 ? scales[row0 + 1] : 0.0f;
    const float sc2 = h2 ? scales[row0 + 2] : 0.0f, sc3 = h3 ? scales[row0 + 3] : 0.0f;
    device const uchar* qbase = W + (size_t)N * 4;
    device const char4* q0p = (device const char4*)(qbase + (size_t)row0 * K);
    device const char4* q1p = (device const char4*)(qbase + (size_t)(row0 + (h1 ? 1 : 0)) * K);
    device const char4* q2p = (device const char4*)(qbase + (size_t)(row0 + (h2 ? 2 : 0)) * K);
    device const char4* q3p = (device const char4*)(qbase + (size_t)(row0 + (h3 ? 3 : 0)) * K);
    device const float4* xp = (device const float4*)X;
    const int K16 = K >> 4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    // Two rounds in flight: load round r+1's weights and x before computing round r.
    // K16/32 rounds per lane: 144/32 = 4.5 -> lanes 0..15 get 5 rounds, 16..31 get 4.
    char4 w0a[4], w0b[4], w1a[4], w1b[4], w2a[4], w2b[4], w3a[4], w3b[4];
    float4 xa[4], xb[4];
    int k = int(lane);
    if (k < K16) {
        const int k4 = k * 4;
        w0a[0] = q0p[k4]; w0a[1] = q0p[k4 + 1]; w0a[2] = q0p[k4 + 2]; w0a[3] = q0p[k4 + 3];
        w1a[0] = q1p[k4]; w1a[1] = q1p[k4 + 1]; w1a[2] = q1p[k4 + 2]; w1a[3] = q1p[k4 + 3];
        w2a[0] = q2p[k4]; w2a[1] = q2p[k4 + 1]; w2a[2] = q2p[k4 + 2]; w2a[3] = q2p[k4 + 3];
        w3a[0] = q3p[k4]; w3a[1] = q3p[k4 + 1]; w3a[2] = q3p[k4 + 2]; w3a[3] = q3p[k4 + 3];
        xa[0] = xp[k4]; xa[1] = xp[k4 + 1]; xa[2] = xp[k4 + 2]; xa[3] = xp[k4 + 3];
    }
    for (; k < K16; k += 32) {
        const bool more = (k + 32) < K16;
        if (more) {
            const int k4 = (k + 32) * 4;
            w0b[0] = q0p[k4]; w0b[1] = q0p[k4 + 1]; w0b[2] = q0p[k4 + 2]; w0b[3] = q0p[k4 + 3];
            w1b[0] = q1p[k4]; w1b[1] = q1p[k4 + 1]; w1b[2] = q1p[k4 + 2]; w1b[3] = q1p[k4 + 3];
            w2b[0] = q2p[k4]; w2b[1] = q2p[k4 + 1]; w2b[2] = q2p[k4 + 2]; w2b[3] = q2p[k4 + 3];
            w3b[0] = q3p[k4]; w3b[1] = q3p[k4 + 1]; w3b[2] = q3p[k4 + 2]; w3b[3] = q3p[k4 + 3];
            xb[0] = xp[k4]; xb[1] = xp[k4 + 1]; xb[2] = xp[k4 + 2]; xb[3] = xp[k4 + 3];
        }
        // consume round k (exact original accumulation order per row)
        a0 += dot(float4(w0a[0]), xa[0]) + dot(float4(w0a[1]), xa[1]) + dot(float4(w0a[2]), xa[2]) + dot(float4(w0a[3]), xa[3]);
        if (h1) a1 += dot(float4(w1a[0]), xa[0]) + dot(float4(w1a[1]), xa[1]) + dot(float4(w1a[2]), xa[2]) + dot(float4(w1a[3]), xa[3]);
        if (h2) a2 += dot(float4(w2a[0]), xa[0]) + dot(float4(w2a[1]), xa[1]) + dot(float4(w2a[2]), xa[2]) + dot(float4(w2a[3]), xa[3]);
        if (h3) a3 += dot(float4(w3a[0]), xa[0]) + dot(float4(w3a[1]), xa[1]) + dot(float4(w3a[2]), xa[2]) + dot(float4(w3a[3]), xa[3]);
        for (int u = 0; u < 4; ++u) { w0a[u] = w0b[u]; w1a[u] = w1b[u]; w2a[u] = w2b[u]; w3a[u] = w3b[u]; xa[u] = xb[u]; }
    }
    const float v0 = simd_sum(a0) * sc0; if (lane == 0) Y[row0] = v0;
    if (h1) { const float v1 = simd_sum(a1) * sc1; if (lane == 0) Y[row0 + 1] = v1; }
    if (h2) { const float v2 = simd_sum(a2) * sc2; if (lane == 0) Y[row0 + 2] = v2; }
    if (h3) { const float v3 = simd_sum(a3) * sc3; if (lane == 0) Y[row0 + 3] = v3; }
}

// --- Q8_ROW simdgroup_matrix 8x64 GEMM for M=2..8
kernel void ink_linear_q8row_mm8(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant int& N       [[buffer(3)]],
    constant int& K       [[buffer(4)]],
    constant int& M       [[buffer(5)]],
    constant int& row0    [[buffer(6)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half sA[8 * 32];
    threadgroup half sB[64 * 32];
    const int n0 = int(tg) * 64;
    if (n0 >= N) return;
    device const float* scales = (device const float*)W;
    device const char* qw = (device const char*)(W + (size_t)N * 4);
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int k0 = 0; k0 < K; k0 += 32) {
        const int ar = int(tid >> 5), ac = int(tid & 31u);
        sA[tid] = (ar < M && k0 + ac < K) ? half(X[(size_t)ar * K + k0 + ac]) : half(0.0h);
        for (uint idx = tid * 4; idx < 64 * 32; idx += 256 * 4) {
            const int r = int(idx >> 5), c = int(idx & 31u), gn = n0 + r;
            if (gn < N && k0 + c + 3 < K)
                *((threadgroup half4*)(sB + r * 32 + c)) = half4(float4(*((device const char4*)(qw + (size_t)gn * K + k0 + c))));
            else
                for (int u = 0; u < 4; ++u) sB[r * 32 + c + u] = (gn < N && k0 + c + u < K) ? half(float(qw[(size_t)gn * K + k0 + c + u])) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 4; ++kk) {
            simdgroup_half8x8 a0, b0;
            simdgroup_load(a0, sA + kk * 8, 32);
            simdgroup_load(b0, sB + (int(sg) * 8) * 32 + kk * 8, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a0, b0, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint qid = lane >> 2;
    const int gm = int((qid & 4u) + ((lane >> 1) & 3u));
    const int gn = n0 + int(sg) * 8 + int((qid & 2u) * 2u + (lane & 1u) * 2u);
    if (gm < M) {
        if (gn < N) Y[(size_t)gm * N + gn] = acc.thread_elements()[0] * scales[gn];
        if (gn + 1 < N) Y[(size_t)gm * N + gn + 1] = acc.thread_elements()[1] * scales[gn + 1];
    }
}

// --- Fused Unembed + Per-TG Argmax (ZERO 800 KB bd_logits DRAM write/read for DSpark Markov steps!)
kernel void ink_unembed_argmax_q8row(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* part_v  [[buffer(2)]],
    device int* part_i    [[buffer(3)]],
    constant int& N       [[buffer(4)]],
    constant int& K       [[buffer(5)]],
    device int* fin       [[buffer(6)]],   // [1] per-row finite flag (host init 1); 0 iff a checked (g%67==0) logit is non-finite
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    threadgroup float sh_v[8];
    threadgroup int sh_i[8];
    const uint sg = tid >> 5, lane = tid & 31;
    const int row0 = int(tg) * 32 + int(sg) * 4;
    float bv = -1e30f; int bi = 0;
    if (row0 < N) {
        const bool h1 = (row0 + 1) < N, h2 = (row0 + 2) < N, h3 = (row0 + 3) < N;
        device const float* scales = (device const float*)W;
        device const uchar* qbase = W + (size_t)N * 4;
        device const char4* q0p = (device const char4*)(qbase + (size_t)row0 * K);
        device const char4* q1p = (device const char4*)(qbase + (size_t)(row0 + (h1 ? 1 : 0)) * K);
        device const char4* q2p = (device const char4*)(qbase + (size_t)(row0 + (h2 ? 2 : 0)) * K);
        device const char4* q3p = (device const char4*)(qbase + (size_t)(row0 + (h3 ? 3 : 0)) * K);
        device const float4* xp = (device const float4*)X;
        const int K16 = K >> 4;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int k = int(lane); k < K16; k += 32) {
            const int k4 = k * 4;
            const float4 x0 = xp[k4], x1 = xp[k4 + 1], x2 = xp[k4 + 2], x3 = xp[k4 + 3];
            a0 += dot(float4(q0p[k4]), x0) + dot(float4(q0p[k4 + 1]), x1) + dot(float4(q0p[k4 + 2]), x2) + dot(float4(q0p[k4 + 3]), x3);
            if (h1) a1 += dot(float4(q1p[k4]), x0) + dot(float4(q1p[k4 + 1]), x1) + dot(float4(q1p[k4 + 2]), x2) + dot(float4(q1p[k4 + 3]), x3);
            if (h2) a2 += dot(float4(q2p[k4]), x0) + dot(float4(q2p[k4 + 1]), x1) + dot(float4(q2p[k4 + 2]), x2) + dot(float4(q2p[k4 + 3]), x3);
            if (h3) a3 += dot(float4(q3p[k4]), x0) + dot(float4(q3p[k4 + 1]), x1) + dot(float4(q3p[k4 + 2]), x2) + dot(float4(q3p[k4 + 3]), x3);
        }
        const float v0 = simd_sum(a0) * scales[row0];
        bv = v0; bi = row0;
        if (row0 % 67 == 0 && lane == 0 && !(v0 == v0 && abs(v0) != INFINITY))
            atomic_fetch_and_explicit((device atomic_int*)&fin[0], 0, memory_order_relaxed);
        if (h1) { const float v1 = simd_sum(a1) * scales[row0 + 1]; if (v1 > bv) { bv = v1; bi = row0 + 1; } }
        if ((row0 + 1) % 67 == 0 && lane == 0 && h1) {
            const float v1 = simd_sum(a1) * scales[row0 + 1];
            if (!(v1 == v1 && abs(v1) != INFINITY)) atomic_fetch_and_explicit((device atomic_int*)&fin[0], 0, memory_order_relaxed);
        }
        if (h2) { const float v2 = simd_sum(a2) * scales[row0 + 2]; if (v2 > bv) { bv = v2; bi = row0 + 2; } }
        if ((row0 + 2) % 67 == 0 && lane == 0 && h2) {
            const float v2 = simd_sum(a2) * scales[row0 + 2];
            if (!(v2 == v2 && abs(v2) != INFINITY)) atomic_fetch_and_explicit((device atomic_int*)&fin[0], 0, memory_order_relaxed);
        }
        if (h3) { const float v3 = simd_sum(a3) * scales[row0 + 3]; if (v3 > bv) { bv = v3; bi = row0 + 3; } }
        if ((row0 + 3) % 67 == 0 && lane == 0 && h3) {
            const float v3 = simd_sum(a3) * scales[row0 + 3];
            if (!(v3 == v3 && abs(v3) != INFINITY)) atomic_fetch_and_explicit((device atomic_int*)&fin[0], 0, memory_order_relaxed);
        }
    }
    if (lane == 0) { sh_v[sg] = bv; sh_i[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tv = sh_v[0]; int ti = sh_i[0];
        for (int s = 1; s < 8; ++s) {
            if (sh_v[s] > tv || (sh_v[s] == tv && sh_i[s] < ti)) { tv = sh_v[s]; ti = sh_i[s]; }
        }
        part_v[tg] = tv; part_i[tg] = ti;
    }
}

kernel void ink_unembed_argmax_bf16(
    device const ushort* W [[buffer(0)]],
    device const float* X  [[buffer(1)]],
    device float* part_v   [[buffer(2)]],
    device int* part_i     [[buffer(3)]],
    constant int& N        [[buffer(4)]],
    constant int& K        [[buffer(5)]],
    device int* fin        [[buffer(6)]],   // [1] finite flag; 0 iff a checked (g%67==0) logit is non-finite
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    threadgroup float sh_v[8];
    threadgroup int sh_i[8];
    const uint sg = tid >> 5, lane = tid & 31;
    const int row0 = int(tg) * 32 + int(sg) * 4;
    float bv = -1e30f; int bi = 0;
    if (row0 < N) {
        const bool h1 = (row0 + 1) < N, h2 = (row0 + 2) < N, h3 = (row0 + 3) < N;
        device const ushort4* w0p = (device const ushort4*)(W + (size_t)row0 * K);
        device const ushort4* w1p = (device const ushort4*)(W + (size_t)(row0 + (h1 ? 1 : 0)) * K);
        device const ushort4* w2p = (device const ushort4*)(W + (size_t)(row0 + (h2 ? 2 : 0)) * K);
        device const ushort4* w3p = (device const ushort4*)(W + (size_t)(row0 + (h3 ? 3 : 0)) * K);
        device const float4* xp = (device const float4*)X;
        const int K8 = K >> 3;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int k = int(lane); k < K8; k += 32) {
            const int k2 = k * 2;
            const float4 x0 = xp[k2], x1 = xp[k2 + 1];
            a0 += dot(bf16x4_to_f32(w0p[k2]), x0) + dot(bf16x4_to_f32(w0p[k2 + 1]), x1);
            if (h1) a1 += dot(bf16x4_to_f32(w1p[k2]), x0) + dot(bf16x4_to_f32(w1p[k2 + 1]), x1);
            if (h2) a2 += dot(bf16x4_to_f32(w2p[k2]), x0) + dot(bf16x4_to_f32(w2p[k2 + 1]), x1);
            if (h3) a3 += dot(bf16x4_to_f32(w3p[k2]), x0) + dot(bf16x4_to_f32(w3p[k2 + 1]), x1);
        }
        bv = simd_sum(a0); bi = row0;
        if (row0 % 67 == 0 && lane == 0 && !(bv == bv && abs(bv) != INFINITY))
            atomic_fetch_and_explicit((device atomic_int*)&fin[0], 0, memory_order_relaxed);
        if (h1) { const float v1 = simd_sum(a1); if (v1 > bv) { bv = v1; bi = row0 + 1; }
                  if ((row0 + 1) % 67 == 0 && lane == 0 && !(v1 == v1 && abs(v1) != INFINITY))
                      atomic_fetch_and_explicit((device atomic_int*)&fin[0], 0, memory_order_relaxed); }
        if (h2) { const float v2 = simd_sum(a2); if (v2 > bv) { bv = v2; bi = row0 + 2; }
                  if ((row0 + 2) % 67 == 0 && lane == 0 && !(v2 == v2 && abs(v2) != INFINITY))
                      atomic_fetch_and_explicit((device atomic_int*)&fin[0], 0, memory_order_relaxed); }
        if (h3) { const float v3 = simd_sum(a3); if (v3 > bv) { bv = v3; bi = row0 + 3; }
                  if ((row0 + 3) % 67 == 0 && lane == 0 && !(v3 == v3 && abs(v3) != INFINITY))
                      atomic_fetch_and_explicit((device atomic_int*)&fin[0], 0, memory_order_relaxed); }
    }
    if (lane == 0) { sh_v[sg] = bv; sh_i[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tv = sh_v[0]; int ti = sh_i[0];
        for (int s = 1; s < 8; ++s) {
            if (sh_v[s] > tv || (sh_v[s] == tv && sh_i[s] < ti)) { tv = sh_v[s]; ti = sh_i[s]; }
        }
        part_v[tg] = tv; part_i[tg] = ti;
    }
}

kernel void ink_unembed_argmax_sk6(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* part_v  [[buffer(2)]],
    device int* part_i    [[buffer(3)]],
    constant int& N       [[buffer(4)]],
    constant int& K       [[buffer(5)]],
    device int* fin       [[buffer(6)]],   // [1] finite flag; 0 iff a checked (g%67==0) logit is non-finite
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    threadgroup float sh_v[8];
    threadgroup int sh_i[8];
    const uint sg = tid >> 5, lane = tid & 31;
    const int row0 = int(tg) * 16 + int(sg) * 2;
    float bv = -1e30f; int bi = 0;
    if (row0 < N) {
        const bool h1 = (row0 + 1) < N;
        constexpr int SB = 198;
        const int nsb = K >> 8;
        const size_t rowb = (size_t)nsb * SB;
        device const uchar* r0 = W + (size_t)row0 * rowb;
        device const uchar* r1 = h1 ? (r0 + rowb) : r0;
        float a0 = 0.0f, a1 = 0.0f;
        for (int unit = int(lane); unit < nsb * 32; unit += 32) {
            const int sbi = unit >> 5, u = unit & 31, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
            device const float4* xp = (device const float4*)(X + sbi * 256 + j);
            const float4 x0 = xp[0], x1 = xp[1];
            {
                device const uchar* blk = r0 + (size_t)sbi * SB;
                const float eff = float(as_type<half>(ld16(blk))) * (float(blk[2 + g]) * (1.0f / 255.0f));
                float4 w0, w1; sk_w8<6>(blk + 6, j, w0, w1);
                a0 = fma(eff, dot(w0, x0) + dot(w1, x1), a0);
            }
            if (h1) {
                device const uchar* blk = r1 + (size_t)sbi * SB;
                const float eff = float(as_type<half>(ld16(blk))) * (float(blk[2 + g]) * (1.0f / 255.0f));
                float4 w0, w1; sk_w8<6>(blk + 6, j, w0, w1);
                a1 = fma(eff, dot(w0, x0) + dot(w1, x1), a1);
            }
        }
        bv = simd_sum(a0); bi = row0;
        if (row0 % 67 == 0 && lane == 0 && !(bv == bv && abs(bv) != INFINITY))
            atomic_fetch_and_explicit((device atomic_int*)&fin[0], 0, memory_order_relaxed);
        if (h1) { const float v1 = simd_sum(a1); if (v1 > bv) { bv = v1; bi = row0 + 1; } }
        if ((row0 + 1) % 67 == 0 && lane == 0 && h1) {
            const float v1 = simd_sum(a1);
            if (!(v1 == v1 && abs(v1) != INFINITY)) atomic_fetch_and_explicit((device atomic_int*)&fin[0], 0, memory_order_relaxed);
        }
    }
    if (lane == 0) { sh_v[sg] = bv; sh_i[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tv = sh_v[0]; int ti = sh_i[0];
        for (int s = 1; s < 8; ++s) {
            if (sh_v[s] > tv || (sh_v[s] == tv && sh_i[s] < ti)) { tv = sh_v[s]; ti = sh_i[s]; }
        }
        part_v[tg] = tv; part_i[tg] = ti;
    }
}

kernel void ink_argmax_part_reduce(
    device const float* part_v [[buffer(0)]],
    device const int* part_i   [[buffer(1)]],
    device int* out_id         [[buffer(2)]],
    constant int& n_parts      [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh_v[256];
    threadgroup int sh_i[256];
    float bv = -1e30f; int bi = 0;
    for (int i = int(tid); i < n_parts; i += 256) {
        const float v = part_v[i]; const int idx = part_i[i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    sh_v[tid] = bv; sh_i[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sh_v[tid + s] > sh_v[tid] || (sh_v[tid + s] == sh_v[tid] && sh_i[tid + s] < sh_i[tid])) {
                sh_v[tid] = sh_v[tid + s]; sh_i[tid] = sh_i[tid + s];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out_id[0] = sh_i[0];
}

// --- Multi-row Fused Unembed + Per-TG Argmax for M = 2..16 (ZERO logits DRAM write/read!)
// grid (nparts, 1, 1), 256 threads -> writes part_v[m * nparts + tg], part_i[m * nparts + tg]
kernel void ink_unembed_argmax_m_bf16(
    device const ushort* W [[buffer(0)]],
    device const float* X  [[buffer(1)]],
    device float* part_v   [[buffer(2)]],
    device int* part_i     [[buffer(3)]],
    constant int& N        [[buffer(4)]],
    constant int& K        [[buffer(5)]],
    constant int& M        [[buffer(6)]],
    constant int& nparts   [[buffer(7)]],
    device int* fin        [[buffer(8)]],   // [M] per-row finite flag; 0 iff a checked (g%67==0) logit is non-finite
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    threadgroup float sh_v[8 * 8];
    threadgroup int sh_i[8 * 8];
    const uint sg = tid >> 5, lane = tid & 31;
    const int row0 = int(tg) * 16 + int(sg) * 2;
    const bool h0 = row0 < N, h1 = (row0 + 1) < N;
    const int K4 = K >> 2;
    device const ushort4* w0p = (device const ushort4*)(W + (size_t)(h0 ? row0 : 0) * K);
    device const ushort4* w1p = (device const ushort4*)(W + (size_t)(h1 ? (row0 + 1) : 0) * K);

    for (int m0 = 0; m0 < M; m0 += 8) {
        const int mm = min(8, M - m0);
        float a0[8] = {0,0,0,0,0,0,0,0}, a1[8] = {0,0,0,0,0,0,0,0};
        if (h0) {
            for (int k = int(lane); k < K4; k += 32) {
                const float4 w0 = bf16x4_to_f32(w0p[k]);
                const float4 w1 = h1 ? bf16x4_to_f32(w1p[k]) : float4(0.0f);
                for (int i = 0; i < mm; ++i) {
                    const float4 xv = ((device const float4*)(X + (size_t)(m0 + i) * K))[k];
                    a0[i] += dot(w0, xv);
                    if (h1) a1[i] += dot(w1, xv);
                }
            }
        }
        for (int i = 0; i < mm; ++i) {
            float bv = h0 ? simd_sum(a0[i]) : -1e30f;
            int bi = row0;
            if (h0 && row0 % 67 == 0 && lane == 0 && !(bv == bv && abs(bv) != INFINITY))
                atomic_fetch_and_explicit((device atomic_int*)&fin[m0 + i], 0, memory_order_relaxed);
            if (h1) {
                const float v1 = simd_sum(a1[i]);
                if (v1 > bv) { bv = v1; bi = row0 + 1; }
                if ((row0 + 1) % 67 == 0 && lane == 0 && !(v1 == v1 && abs(v1) != INFINITY))
                    atomic_fetch_and_explicit((device atomic_int*)&fin[m0 + i], 0, memory_order_relaxed);
            }
            if (lane == 0) { sh_v[i * 8 + sg] = bv; sh_i[i * 8 + sg] = bi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(mm)) {
            const int i = int(tid);
            float tv = sh_v[i * 8 + 0]; int ti = sh_i[i * 8 + 0];
            for (int s = 1; s < 8; ++s) {
                const float sv = sh_v[i * 8 + s]; const int si = sh_i[i * 8 + s];
                if (sv > tv || (sv == tv && si < ti)) { tv = sv; ti = si; }
            }
            part_v[(size_t)(m0 + i) * nparts + tg] = tv;
            part_i[(size_t)(m0 + i) * nparts + tg] = ti;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void ink_unembed_argmax_m_q8row(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* part_v  [[buffer(2)]],
    device int* part_i    [[buffer(3)]],
    constant int& N       [[buffer(4)]],
    constant int& K       [[buffer(5)]],
    constant int& M       [[buffer(6)]],
    constant int& nparts  [[buffer(7)]],
    device int* fin       [[buffer(8)]],   // [M] per-row finite flag; 0 iff a checked (g%67==0) logit is non-finite
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    threadgroup float sh_v[8 * 8];
    threadgroup int sh_i[8 * 8];
    const uint sg = tid >> 5, lane = tid & 31;
    const int row0 = int(tg) * 16 + int(sg) * 2;
    const bool h0 = row0 < N, h1 = (row0 + 1) < N;
    device const float* scales = (device const float*)W;
    const float sc0 = h0 ? scales[row0] : 0.0f;
    const float sc1 = h1 ? scales[row0 + 1] : 0.0f;
    device const uchar* qbase = W + (size_t)N * 4;
    device const char4* q0p = (device const char4*)(qbase + (size_t)(h0 ? row0 : 0) * K);
    device const char4* q1p = (device const char4*)(qbase + (size_t)(h1 ? (row0 + 1) : 0) * K);
    const int K4 = K >> 2;

    for (int m0 = 0; m0 < M; m0 += 8) {
        const int mm = min(8, M - m0);
        float a0[8] = {0,0,0,0,0,0,0,0}, a1[8] = {0,0,0,0,0,0,0,0};
        if (h0) {
            for (int k = int(lane); k < K4; k += 32) {
                const float4 w0 = float4(q0p[k]);
                const float4 w1 = h1 ? float4(q1p[k]) : float4(0.0f);
                for (int i = 0; i < mm; ++i) {
                    const float4 xv = ((device const float4*)(X + (size_t)(m0 + i) * K))[k];
                    a0[i] += dot(w0, xv);
                    if (h1) a1[i] += dot(w1, xv);
                }
            }
        }
        for (int i = 0; i < mm; ++i) {
            float bv = h0 ? (simd_sum(a0[i]) * sc0) : -1e30f;
            int bi = row0;
            if (h0 && row0 % 67 == 0 && lane == 0 && !(bv == bv && abs(bv) != INFINITY))
                atomic_fetch_and_explicit((device atomic_int*)&fin[m0 + i], 0, memory_order_relaxed);
            if (h1) {
                const float v1 = simd_sum(a1[i]) * sc1;
                if (v1 > bv) { bv = v1; bi = row0 + 1; }
                if ((row0 + 1) % 67 == 0 && lane == 0 && !(v1 == v1 && abs(v1) != INFINITY))
                    atomic_fetch_and_explicit((device atomic_int*)&fin[m0 + i], 0, memory_order_relaxed);
            }
            if (lane == 0) { sh_v[i * 8 + sg] = bv; sh_i[i * 8 + sg] = bi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(mm)) {
            const int i = int(tid);
            float tv = sh_v[i * 8 + 0]; int ti = sh_i[i * 8 + 0];
            for (int s = 1; s < 8; ++s) {
                const float sv = sh_v[i * 8 + s]; const int si = sh_i[i * 8 + s];
                if (sv > tv || (sv == tv && si < ti)) { tv = sv; ti = si; }
            }
            part_v[(size_t)(m0 + i) * nparts + tg] = tv;
            part_i[(size_t)(m0 + i) * nparts + tg] = ti;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void ink_unembed_argmax_m_sk6(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* part_v  [[buffer(2)]],
    device int* part_i    [[buffer(3)]],
    constant int& N       [[buffer(4)]],
    constant int& K       [[buffer(5)]],
    constant int& M       [[buffer(6)]],
    constant int& nparts  [[buffer(7)]],
    device int* fin       [[buffer(8)]],   // [M] per-row finite flag; 0 iff a checked (g%67==0) logit is non-finite
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    threadgroup float sh_v[8 * 8];
    threadgroup int sh_i[8 * 8];
    const uint sg = tid >> 5, lane = tid & 31;
    const int row0 = int(tg) * 16 + int(sg) * 2;
    const bool h0 = row0 < N, h1 = (row0 + 1) < N;
    constexpr int SB = 198;
    const int nsb = K >> 8;
    const size_t rowb = (size_t)nsb * SB;
    device const uchar* r0 = W + (size_t)(h0 ? row0 : 0) * rowb;
    device const uchar* r1 = h1 ? (r0 + rowb) : r0;

    for (int m0 = 0; m0 < M; m0 += 8) {
        const int mm = min(8, M - m0);
        float a0[8] = {0,0,0,0,0,0,0,0}, a1[8] = {0,0,0,0,0,0,0,0};
        if (h0) {
            for (int unit = int(lane); unit < nsb * 32; unit += 32) {
                const int sbi = unit >> 5, u = unit & 31, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
                device const uchar* b0 = r0 + (size_t)sbi * SB;
                const float e0 = float(as_type<half>(ld16(b0))) * (float(b0[2 + g]) * (1.0f / 255.0f));
                float4 w00, w01;
                sk_w8<6>(b0 + 6, j, w00, w01);
                float e1 = 0.0f; float4 w10 = 0.0f, w11 = 0.0f;
                if (h1) {
                    device const uchar* b1 = r1 + (size_t)sbi * SB;
                    e1 = float(as_type<half>(ld16(b1))) * (float(b1[2 + g]) * (1.0f / 255.0f));
                    sk_w8<6>(b1 + 6, j, w10, w11);
                }
                for (int i = 0; i < mm; ++i) {
                    device const float4* xp = (device const float4*)(X + (size_t)(m0 + i) * K + sbi * 256 + j);
                    const float4 x0 = xp[0], x1 = xp[1];
                    a0[i] = fma(e0, dot(w00, x0) + dot(w01, x1), a0[i]);
                    if (h1) a1[i] = fma(e1, dot(w10, x0) + dot(w11, x1), a1[i]);
                }
            }
        }
        for (int i = 0; i < mm; ++i) {
            float bv = h0 ? simd_sum(a0[i]) : -1e30f;
            int bi = row0;
            if (h0 && row0 % 67 == 0 && lane == 0 && !(bv == bv && abs(bv) != INFINITY))
                atomic_fetch_and_explicit((device atomic_int*)&fin[m0 + i], 0, memory_order_relaxed);
            if (h1) {
                const float v1 = simd_sum(a1[i]);
                if (v1 > bv) { bv = v1; bi = row0 + 1; }
                if ((row0 + 1) % 67 == 0 && lane == 0 && !(v1 == v1 && abs(v1) != INFINITY))
                    atomic_fetch_and_explicit((device atomic_int*)&fin[m0 + i], 0, memory_order_relaxed);
            }
            if (lane == 0) { sh_v[i * 8 + sg] = bv; sh_i[i * 8 + sg] = bi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(mm)) {
            const int i = int(tid);
            float tv = sh_v[i * 8 + 0]; int ti = sh_i[i * 8 + 0];
            for (int s = 1; s < 8; ++s) {
                const float sv = sh_v[i * 8 + s]; const int si = sh_i[i * 8 + s];
                if (sv > tv || (sv == tv && si < ti)) { tv = sv; ti = si; }
            }
            part_v[(size_t)(m0 + i) * nparts + tg] = tv;
            part_i[(size_t)(m0 + i) * nparts + tg] = ti;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Multi-row partial argmax reduction: grid (M, 1, 1), 256 threads
kernel void ink_argmax_part_reduce_m(
    device const float* part_v [[buffer(0)]],
    device const int* part_i   [[buffer(1)]],
    device int* out_ids        [[buffer(2)]],
    constant int& n_parts      [[buffer(3)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh_v[256];
    threadgroup int sh_i[256];
    device const float* pv = part_v + (size_t)m * n_parts;
    device const int*   pi = part_i + (size_t)m * n_parts;
    float bv = -1e30f; int bi = 0;
    for (int i = int(tid); i < n_parts; i += 256) {
        const float v = pv[i]; const int idx = pi[i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    sh_v[tid] = bv; sh_i[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sh_v[tid + s] > sh_v[tid] || (sh_v[tid + s] == sh_v[tid] && sh_i[tid + s] < sh_i[tid])) {
                sh_v[tid] = sh_v[tid + s]; sh_i[tid] = sh_i[tid + s];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out_ids[m] = sh_i[0];
}

// --- I4G64S -> f16 dequant converter (MPP trunk staging, one-time init cost) ---
// One thread per 64-column group: reads fp16 scale+zneg and 32 packed bytes,
// writes 64 halfs. Layout contract identical to ink_linear_i4g64s_mv1.
kernel void ink_mpp_i4g64s_to_f16(
    device const uchar* W [[buffer(0)]],
    device half* DST      [[buffer(1)]],
    constant int& N       [[buffer(2)]],
    constant int& K       [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    const int ng = K >> 6;
    if (int(gid) >= N * ng) return;
    const int row = int(gid) / ng;
    const int g   = int(gid) % ng;
    const size_t plane_sz = (size_t)N * ng * 2;
    device const half* scales = (device const half*)W;
    device const half* znegs  = (device const half*)(W + plane_sz);
    device const uchar* qrow  = W + plane_sz * 2 + (size_t)row * (K >> 1) + g * 32;
    const float sc = float(scales[(size_t)row * ng + g]);
    const float zn = float(znegs[(size_t)row * ng + g]);
    device half* out = DST + (size_t)row * K + g * 64;
    device const uint4* pp = (device const uint4*)qrow;
    const uint4 u0 = pp[0], u1 = pp[1];
    const uint us[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    #pragma unroll
    for (int wi = 0; wi < 8; ++wi) {
        #pragma unroll
        for (int nib = 0; nib < 8; ++nib) {
            const float qv = float((us[wi] >> (nib * 4)) & 15u);
            out[wi * 8 + nib] = half(sc * (qv - zn));
        }
    }
}

// --- I4G64S GEMV (int4 group-64 symmetric-zneg) for M==1 ---
// Format (tools/squant/trunk_int4_convert.py, design/i4g64a-metal-kernel-spec.md):
//   plane0: scales fp16[N * ng]   (ng = K/64)
//   plane1: zneg   fp16[N * ng]
//   plane2: packed nibbles uchar[N * K/2], byte j of row r covers cols (2j, 2j+1),
//           lo nibble = col 2j. dequant: w = scale * (q - zneg).
// GEMV factorization per row: out = sum_g scale_g * (sum_c q_c*x_c - zneg_g * sum_c x_c).
// Two accumulators per lane: accA = sum_g scale_g*dotq_g, accB = sum_g scale_g*zneg_g*xsum_g.
// Lane unit = exactly one 64-column group (32 payload bytes = 2 x uint4), so group
// dequant state never crosses lanes. X reads are float4 x16 per group (64 floats).
// NOTE: accumulation order differs from any CPU reference — this kernel is the sole
// implementation of I4G64S math (format owner), so intra-pack determinism is what matters;
// correctness is verified by epsilon-CPU-reference + smoke, per spec section 4.
kernel void ink_linear_i4g64s_mv1(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant int& N       [[buffer(3)]],
    constant int& K       [[buffer(4)]],
    constant int& M       [[buffer(5)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    (void)M;
    const uint sg = tid >> 5, lane = tid & 31;
    const int row0 = int(tg) * 32 + int(sg) * 4;
    if (row0 >= N) return;
    const bool h1 = (row0 + 1) < N, h2 = (row0 + 2) < N, h3 = (row0 + 3) < N;
    const int ng = K >> 6;
    const size_t plane_sz = (size_t)N * ng * 2;   // bytes per fp16 plane
    device const half* scales = (device const half*)W;
    device const half* znegs  = (device const half*)(W + plane_sz);
    device const uchar* qbase = W + plane_sz * 2;
    const int Kp = K >> 1;  // payload bytes per row
    device const uchar* r0p = qbase + (size_t)row0 * Kp;
    device const uchar* r1p = qbase + (size_t)(row0 + (h1 ? 1 : 0)) * Kp;
    device const uchar* r2p = qbase + (size_t)(row0 + (h2 ? 2 : 0)) * Kp;
    device const uchar* r3p = qbase + (size_t)(row0 + (h3 ? 3 : 0)) * Kp;
    device const float4* xp = (device const float4*)X;
    float a0 = 0.f, b0 = 0.f, a1 = 0.f, b1 = 0.f, a2 = 0.f, b2 = 0.f, a3 = 0.f, b3 = 0.f;
    for (int g = int(lane); g < ng; g += 32) {
        // x for this group: 16 float4 = 64 floats
        const int x0i = g * 16;
        float xs = 0.0f;
        float4 xv[16];
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            xv[t] = xp[x0i + t];
            xs += xv[t].x + xv[t].y + xv[t].z + xv[t].w;
        }
        // 4 rows x same group
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const bool hr = (r == 0) || (r == 1 && h1) || (r == 2 && h2) || (r == 3 && h3);
            if (!hr) continue;
            device const uchar* rp = (r == 0) ? r0p : (r == 1) ? r1p : (r == 2) ? r2p : r3p;
            device const uint4* pp = (device const uint4*)(rp + g * 32);
            const uint4 u0 = pp[0], u1 = pp[1];
            float dq = 0.0f;
            {
                // 8 uint32 lanes worth of nibbles = 64 columns, in column order.
                // SIMD nibble expansion (see fused twin): even/odd byte-nibble split,
                // 2x uchar4 extracts + float4 dots replace 8 scalar shift/mask chains.
                const uint us[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
                #pragma unroll
                for (int wi = 0; wi < 8; ++wi) {
                    const uint ue = us[wi] & 0x0F0F0F0Fu;
                    const uint uo = (us[wi] >> 4) & 0x0F0F0F0Fu;
                    const uchar4 qbe = as_type<uchar4>(ue);
                    const uchar4 qbo = as_type<uchar4>(uo);
                    const float4 qe = float4(float(qbe.x), float(qbe.y), float(qbe.z), float(qbe.w));
                    const float4 qo = float4(float(qbo.x), float(qbo.y), float(qbo.z), float(qbo.w));
                    const float4 xe = float4(xv[wi * 2].x, xv[wi * 2].z, xv[wi * 2 + 1].x, xv[wi * 2 + 1].z);
                    const float4 xo = float4(xv[wi * 2].y, xv[wi * 2].w, xv[wi * 2 + 1].y, xv[wi * 2 + 1].w);
                    dq += dot(qe, xe) + dot(qo, xo);
                }
            }
            const int row = row0 + r;
            const float sc = float(scales[(size_t)row * ng + g]);
            const float zn = float(znegs[(size_t)row * ng + g]);
            const float contrib_a = sc * dq;
            const float contrib_b = sc * zn * xs;
            if (r == 0) { a0 += contrib_a; b0 += contrib_b; }
            else if (r == 1) { a1 += contrib_a; b1 += contrib_b; }
            else if (r == 2) { a2 += contrib_a; b2 += contrib_b; }
            else { a3 += contrib_a; b3 += contrib_b; }
        }
    }
    const float v0 = simd_sum(a0) - simd_sum(b0); if (lane == 0) Y[row0] = v0;
    if (h1) { const float v1 = simd_sum(a1) - simd_sum(b1); if (lane == 0) Y[row0 + 1] = v1; }
    if (h2) { const float v2 = simd_sum(a2) - simd_sum(b2); if (lane == 0) Y[row0 + 2] = v2; }
    if (h3) { const float v3 = simd_sum(a3) - simd_sum(b3); if (lane == 0) Y[row0 + 3] = v3; }
}

// --- x int8 quantization prekernel for the I4G64S xq8 GEMV path ---
// Symmetric row-level quantization over the whole K: qs = amax/127, xq = round(x/qs).
// One threadgroup reduces amax in shared memory, then quantizes; K is small (<= few K).
kernel void ink_i4_xquant_row(
    device const float* X [[buffer(0)]],
    device char* XQ       [[buffer(1)]],
    device float* QS      [[buffer(2)]],
    constant int& K       [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tcount [[threads_per_threadgroup]]) {
    threadgroup float red[32];
    float am = 0.0f;
    for (int c = int(tid); c < K; c += int(tcount)) am = max(am, abs(X[c]));
    am = simd_max(am);
    if ((tid & 31u) == 0) red[tid >> 5] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float v = (tid < (tcount >> 5)) ? red[tid] : 0.0f;
        v = simd_max(v);
        if (tid == 0) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float qs = max(red[0] / 127.0f, 1e-12f);
    if (tid == 0) QS[0] = qs;
    const float inv_qs = 1.0f / qs;
    for (int c = int(tid); c < K; c += int(tcount))
        XQ[c] = (char)clamp((int)round(X[c] * inv_qs), -127, 127);
}

// --- I4G64S xq8-prequant GEMV (M==1): integer dot over pre-quantized activations ---
// XQ/QS come from ink_i4_xquant_row. contrib = sc*qs*(idot - zn*isum).
kernel void ink_linear_i4g64s_mv1_xq8p(
    device const uchar* W [[buffer(0)]],
    device const char* XQ [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant int& N       [[buffer(3)]],
    constant int& K       [[buffer(4)]],
    constant int& M       [[buffer(5)]],
    device const float* QS [[buffer(6)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    (void)M;
    const uint sg = tid >> 5, lane = tid & 31;
    const int row0 = int(tg) * 32 + int(sg) * 4;
    if (row0 >= N) return;
    const bool h1 = (row0 + 1) < N, h2 = (row0 + 2) < N, h3 = (row0 + 3) < N;
    const int ng = K >> 6;
    const size_t plane_sz = (size_t)N * ng * 2;
    device const half* scales = (device const half*)W;
    device const half* znegs  = (device const half*)(W + plane_sz);
    device const uchar* qbase = W + plane_sz * 2;
    const int Kp = K >> 1;
    device const uchar* r0p = qbase + (size_t)row0 * Kp;
    device const uchar* r1p = qbase + (size_t)(row0 + (h1 ? 1 : 0)) * Kp;
    device const uchar* r2p = qbase + (size_t)(row0 + (h2 ? 2 : 0)) * Kp;
    device const uchar* r3p = qbase + (size_t)(row0 + (h3 ? 3 : 0)) * Kp;
    const float qs = QS[0];
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int g = int(lane); g < ng; g += 32) {
        // load this group's xq (64 int8 = 4 x char16-ish; use char4 x16 for vector loads)
        device const char4* xq4 = (device const char4*)(XQ + g * 64);
        char xc[64];
        int isum = 0;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            const char4 v = xq4[t];
            xc[t * 4 + 0] = v.x; xc[t * 4 + 1] = v.y; xc[t * 4 + 2] = v.z; xc[t * 4 + 3] = v.w;
            isum += int(v.x) + int(v.y) + int(v.z) + int(v.w);
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const bool hr = (r == 0) || (r == 1 && h1) || (r == 2 && h2) || (r == 3 && h3);
            if (!hr) continue;
            device const uchar* rp = (r == 0) ? r0p : (r == 1) ? r1p : (r == 2) ? r2p : r3p;
            device const uint4* pp = (device const uint4*)(rp + g * 32);
            const uint4 u0 = pp[0], u1 = pp[1];
            const uint us[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
            int idot = 0;
            #pragma unroll
            for (int wi = 0; wi < 8; ++wi) {
                const uint ue = us[wi] & 0x0F0F0F0Fu;
                const uint uo = (us[wi] >> 4) & 0x0F0F0F0Fu;
                const uchar4 qbe = as_type<uchar4>(ue);
                const uchar4 qbo = as_type<uchar4>(uo);
                idot += int(qbe.x) * int(xc[wi * 8 + 0]) + int(qbo.x) * int(xc[wi * 8 + 1])
                      + int(qbe.y) * int(xc[wi * 8 + 2]) + int(qbo.y) * int(xc[wi * 8 + 3])
                      + int(qbe.z) * int(xc[wi * 8 + 4]) + int(qbo.z) * int(xc[wi * 8 + 5])
                      + int(qbe.w) * int(xc[wi * 8 + 6]) + int(qbo.w) * int(xc[wi * 8 + 7]);
            }
            const int row = row0 + r;
            const float sc = float(scales[(size_t)row * ng + g]);
            const float zn = float(znegs[(size_t)row * ng + g]);
            const float contrib = sc * qs * (float(idot) - zn * float(isum));
            if (r == 0) a0 += contrib;
            else if (r == 1) a1 += contrib;
            else if (r == 2) a2 += contrib;
            else a3 += contrib;
        }
    }
    const float v0 = simd_sum(a0); if (lane == 0) Y[row0] = v0;
    if (h1) { const float v1 = simd_sum(a1); if (lane == 0) Y[row0 + 1] = v1; }
    if (h2) { const float v2 = simd_sum(a2); if (lane == 0) Y[row0 + 2] = v2; }
    if (h3) { const float v3 = simd_sum(a3); if (lane == 0) Y[row0 + 3] = v3; }
}

// --- I4G64S xq8 experimental variant: int8-quantized activation integer-dot GEMV (M==1) ---
// design: x quantized symmetric per-row ONCE (inline per lane, K small) is wasteful;
// instead the kernel re-quantizes x per GROUP inside the lane loop — each lane owns
// whole groups, so the quant cost is per-lane-local and exact-reusable within the group:
//   qs_g = amax_g/127, xq = round(x/qs), then int dot q*xq accumulated in int32.
// contrib = sc*qs*(idot - zn*isum) — see /tmp/i4kernel_note.md (design note 2026-12-14).
// Accuracy: x int8 noise ~0.4% RMS, small vs int4 weight noise; H1 gate arbitrates.
// Env-gated comparison kernel — production dispatch still uses ink_linear_i4g64s_mv1.
kernel void ink_linear_i4g64s_mv1_xq8(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant int& N       [[buffer(3)]],
    constant int& K       [[buffer(4)]],
    constant int& M       [[buffer(5)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    (void)M;
    const uint sg = tid >> 5, lane = tid & 31;
    const int row0 = int(tg) * 32 + int(sg) * 4;
    if (row0 >= N) return;
    const bool h1 = (row0 + 1) < N, h2 = (row0 + 2) < N, h3 = (row0 + 3) < N;
    const int ng = K >> 6;
    const size_t plane_sz = (size_t)N * ng * 2;
    device const half* scales = (device const half*)W;
    device const half* znegs  = (device const half*)(W + plane_sz);
    device const uchar* qbase = W + plane_sz * 2;
    const int Kp = K >> 1;
    device const uchar* r0p = qbase + (size_t)row0 * Kp;
    device const uchar* r1p = qbase + (size_t)(row0 + (h1 ? 1 : 0)) * Kp;
    device const uchar* r2p = qbase + (size_t)(row0 + (h2 ? 2 : 0)) * Kp;
    device const uchar* r3p = qbase + (size_t)(row0 + (h3 ? 3 : 0)) * Kp;
    device const float4* xp = (device const float4*)X;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int g = int(lane); g < ng; g += 32) {
        // quantize this group's x (64 floats) to int8 in registers
        const int x0i = g * 16;
        float amax = 0.0f;
        float4 xv[16];
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            xv[t] = xp[x0i + t];
            amax = max(amax, max(max(abs(xv[t].x), abs(xv[t].y)), max(abs(xv[t].z), abs(xv[t].w))));
        }
        const float qs = max(amax / 127.0f, 1e-12f);
        const float inv_qs = 1.0f / qs;
        char xq[64];
        int isum = 0;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            xq[t * 4 + 0] = (char)clamp((int)round(xv[t].x * inv_qs), -127, 127);
            xq[t * 4 + 1] = (char)clamp((int)round(xv[t].y * inv_qs), -127, 127);
            xq[t * 4 + 2] = (char)clamp((int)round(xv[t].z * inv_qs), -127, 127);
            xq[t * 4 + 3] = (char)clamp((int)round(xv[t].w * inv_qs), -127, 127);
            isum += int(xq[t * 4 + 0]) + int(xq[t * 4 + 1]) + int(xq[t * 4 + 2]) + int(xq[t * 4 + 3]);
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const bool hr = (r == 0) || (r == 1 && h1) || (r == 2 && h2) || (r == 3 && h3);
            if (!hr) continue;
            device const uchar* rp = (r == 0) ? r0p : (r == 1) ? r1p : (r == 2) ? r2p : r3p;
            device const uint4* pp = (device const uint4*)(rp + g * 32);
            const uint4 u0 = pp[0], u1 = pp[1];
            const uint us[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
            int idot = 0;
            #pragma unroll
            for (int wi = 0; wi < 8; ++wi) {
                const uint ue = us[wi] & 0x0F0F0F0Fu;
                const uint uo = (us[wi] >> 4) & 0x0F0F0F0Fu;
                const uchar4 qbe = as_type<uchar4>(ue);
                const uchar4 qbo = as_type<uchar4>(uo);
                // columns inside this 8-col tile: e0 o0 e1 o1 e2 o2 e3 o3, base col = wi*8
                idot += int(qbe.x) * int(xq[wi * 8 + 0]) + int(qbo.x) * int(xq[wi * 8 + 1])
                      + int(qbe.y) * int(xq[wi * 8 + 2]) + int(qbo.y) * int(xq[wi * 8 + 3])
                      + int(qbe.z) * int(xq[wi * 8 + 4]) + int(qbo.z) * int(xq[wi * 8 + 5])
                      + int(qbe.w) * int(xq[wi * 8 + 6]) + int(qbo.w) * int(xq[wi * 8 + 7]);
            }
            const int row = row0 + r;
            const float sc = float(scales[(size_t)row * ng + g]);
            const float zn = float(znegs[(size_t)row * ng + g]);
            const float contrib = sc * qs * (float(idot) - zn * float(isum));
            if (r == 0) a0 += contrib;
            else if (r == 1) a1 += contrib;
            else if (r == 2) a2 += contrib;
            else a3 += contrib;
        }
    }
    const float v0 = simd_sum(a0); if (lane == 0) Y[row0] = v0;
    if (h1) { const float v1 = simd_sum(a1); if (lane == 0) Y[row0 + 1] = v1; }
    if (h2) { const float v2 = simd_sum(a2); if (lane == 0) Y[row0 + 2] = v2; }
    if (h3) { const float v3 = simd_sum(a3); if (lane == 0) Y[row0 + 3] = v3; }
}

// --- I4G64S GEMV for M=1..8 (2 rows/SG, mirroring ink_linear_q8row_mv structure) ---
kernel void ink_linear_i4g64s_mv(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant int& N       [[buffer(3)]],
    constant int& K       [[buffer(4)]],
    constant int& M       [[buffer(5)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5, lane = tid & 31;
    const int row0 = int(tg) * 16 + int(sg) * 2;
    if (row0 >= N) return;
    const bool has1 = (row0 + 1) < N;
    const int ng = K >> 6;
    const size_t plane_sz = (size_t)N * ng * 2;
    device const half* scales = (device const half*)W;
    device const half* znegs  = (device const half*)(W + plane_sz);
    device const uchar* qbase = W + plane_sz * 2;
    const int Kp = K >> 1;
    device const uchar* r0p = qbase + (size_t)row0 * Kp;
    device const uchar* r1p = qbase + (size_t)(row0 + (has1 ? 1 : 0)) * Kp;

    float a0[8], b0[8], a1[8], b1[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) { a0[i] = 0.f; b0[i] = 0.f; a1[i] = 0.f; b1[i] = 0.f; }
    for (int g = int(lane); g < ng; g += 32) {
        const int x0i = g * 16;
        // per-M x tiles and sums
        float xs[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) xs[i] = 0.0f;
        // load q nibbles for both rows first (shared across M)
        device const uint4* p0 = (device const uint4*)(r0p + g * 32);
        device const uint4* p1 = (device const uint4*)(r1p + g * 32);
        const uint4 u00 = p0[0], u01 = p0[1];
        const uint4 u10 = p1[0], u11 = p1[1];
        const uint us0[8] = {u00.x, u00.y, u00.z, u00.w, u01.x, u01.y, u01.z, u01.w};
        const uint us1[8] = {u10.x, u10.y, u10.z, u10.w, u11.x, u11.y, u11.z, u11.w};
        float dq0 = 0.0f, dq1 = 0.0f;
        // NOTE: q dot x must be per-M — we cannot share dq across different x rows!
        // Restructure: loop M inside, recompute q dot per M (q unpack shared in registers).
        for (int i = 0; i < M; ++i) {
            device const float4* xp = (device const float4*)(X + (size_t)i * K);
            float xv4s[64];
            float xsum = 0.0f;
            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                const float4 x4 = xp[x0i + t];
                xv4s[t * 4 + 0] = x4.x; xv4s[t * 4 + 1] = x4.y;
                xv4s[t * 4 + 2] = x4.z; xv4s[t * 4 + 3] = x4.w;
                xsum += x4.x + x4.y + x4.z + x4.w;
            }
            xs[i] = xsum;
            float dq0i = 0.0f, dq1i = 0.0f;
            #pragma unroll
            for (int wi = 0; wi < 8; ++wi) {
                #pragma unroll
                for (int nib = 0; nib < 8; ++nib) {
                    const int col = wi * 8 + nib;
                    dq0i += float((us0[wi] >> (nib * 4)) & 15u) * xv4s[col];
                    if (has1) dq1i += float((us1[wi] >> (nib * 4)) & 15u) * xv4s[col];
                }
            }
            const float sc0v = float(scales[(size_t)row0 * ng + g]);
            const float zn0v = float(znegs[(size_t)row0 * ng + g]);
            a0[i] += sc0v * dq0i;
            b0[i] += sc0v * zn0v * xsum;
            if (has1) {
                const float sc1v = float(scales[(size_t)(row0 + 1) * ng + g]);
                const float zn1v = float(znegs[(size_t)(row0 + 1) * ng + g]);
                a1[i] += sc1v * dq1i;
                b1[i] += sc1v * zn1v * xsum;
            }
        }
        (void)dq0; (void)dq1;
    }
    for (int i = 0; i < M; ++i) {
        const float v0 = simd_sum(a0[i]) - simd_sum(b0[i]);
        if (lane == 0) Y[(size_t)i * N + row0] = v0;
        if (has1) {
            const float v1 = simd_sum(a1[i]) - simd_sum(b1[i]);
            if (lane == 0) Y[(size_t)i * N + row0 + 1] = v1;
        }
    }
}

// --- Q8_ROW GEMV for M=1..8 (single DRAM weight pass, ZERO barriers, exact FP32 activations!)
// Fused attention projections (wq, wr, sinks, gate, wk, wv, [k/v sconv dyn]) in ONE dispatch.
// All share K=2304 and read x from b_in3 (q/k/v rows stacked with M_stride). Weights are byte
// offsets into the same sec1 buffer; outputs are independent buffers with per-projection byte
// offsets (all 0 in practice). Parallelism: flattened row space across all projections,
// 4 rows per simdgroup, 8 simdgroups per threadgroup.
// M=1 only (decode). Benefit: one 279-TG kernel replaces 6-8 small back-to-back kernels per
// layer-visit, so warps from different projections interleave on the GPU instead of each small
// kernel draining the pipeline before the next starts.
struct InkAttnProjFusedParams {
    ulong w_off[8];      // byte offset of each projection's weight tensor in W (sec1 buffer)
    uint n_rows[8];      // rows per projection (0 = projection absent)
    uint is_f32[8];      // weight layout code: 0 = Q8_ROW, 1 = F32, 2 = SF4 (nvfp4), 3 = I4G64S
    uint x_off4[8];      // x input byte offset within X, in FLOAT units (off_bytes/4)
    uint out_idx[8];     // output buffer index (see binding order below)
    ulong out_off[8];    // byte offset within that output buffer
    uint rowbase[8];     // prefix sum of n_rows (aligned to 4) - flattened row base
    uint total_rows;     // total aligned rows; grid = ceil(total/32) threadgroups
    uint nproj;
    uint pad[2];
};

kernel void ink_attnproj_fused_mv1(
    device const uchar* W   [[buffer(0)]],
    device const float* X   [[buffer(1)]],   // b_in3: token rows, stride given in floats
    device float* Yq        [[buffer(2)]],
    device float* Yk        [[buffer(3)]],
    device float* Yv        [[buffer(4)]],
    device float* Yr        [[buffer(5)]],
    device float* Ysinks    [[buffer(6)]],
    device float* Ygate     [[buffer(7)]],
    device float* Yksc      [[buffer(8)]],
    device float* Yvsc      [[buffer(9)]],
    constant InkAttnProjFusedParams& P [[buffer(10)]],
    constant int& x_stride  [[buffer(11)]],  // floats per token row in X
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5, lane = tid & 31;
    const int flat = int(tg) * 32 + int(sg) * 4;
    if (flat >= int(P.total_rows)) return;
    // locate projection for this simdgroup's first row (rows within the group may cross
    // a boundary only at aligned edges - all N are multiples of 4, so the whole group
    // of 4 rows is inside ONE projection as long as every n_rows is a multiple of 4).
    int pi = 0;
    while (pi + 1 < int(P.nproj) && flat >= int(P.rowbase[pi + 1])) ++pi;
    if (P.n_rows[pi] == 0) return;
    const int row0 = flat - int(P.rowbase[pi]);
    const uint Np = P.n_rows[pi];
    if (row0 >= int(Np)) return;
    const bool h1 = (row0 + 1) < int(Np), h2 = (row0 + 2) < int(Np), h3 = (row0 + 3) < int(Np);
    constexpr int K = 2304;
    device const uchar* wbase = W + P.w_off[pi];
    device const float4* xp = (device const float4*)(X + P.x_off4[pi]);
    const int K16 = K >> 4;
    (void)x_stride;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (P.is_f32[pi] == 2u) {
        // SF4 (NVFP4) layout: [16B hdr][N x K/2 E2M1 codes][N x K/16 E4M3 scales].
        // Same math as ink_linear_sf4_mv1: one 16-weight block per lane per iter.
        device const float* hdr = (device const float*)wbase;
        const float outer = hdr[0] / hdr[1];
        const int Kc = K >> 1, Ks = K >> 4;
        device const uchar* p_base = wbase + 16;
        device const uchar* s_base = p_base + (size_t)Np * Kc;
        device const uint2* q0p = (device const uint2*)(p_base + (size_t)row0 * Kc);
        device const uint2* q1p = (device const uint2*)(p_base + (size_t)(row0 + (h1 ? 1 : 0)) * Kc);
        device const uint2* q2p = (device const uint2*)(p_base + (size_t)(row0 + (h2 ? 2 : 0)) * Kc);
        device const uint2* q3p = (device const uint2*)(p_base + (size_t)(row0 + (h3 ? 3 : 0)) * Kc);
        device const uchar* s0p = s_base + (size_t)row0 * Ks;
        device const uchar* s1p = s_base + (size_t)(row0 + (h1 ? 1 : 0)) * Ks;
        device const uchar* s2p = s_base + (size_t)(row0 + (h2 ? 2 : 0)) * Ks;
        device const uchar* s3p = s_base + (size_t)(row0 + (h3 ? 3 : 0)) * Ks;
        for (int b = int(lane); b < Ks; b += 32) {
            const float4 x0 = xp[b * 4], x1 = xp[b * 4 + 1], x2 = xp[b * 4 + 2], x3 = xp[b * 4 + 3];
            {
                const uint2 bg = q0p[b];
                const float4 wg0 = float4(kE2M1[bg.x & 15u], kE2M1[(bg.x >> 4) & 15u], kE2M1[(bg.x >> 8) & 15u], kE2M1[(bg.x >> 12) & 15u]);
                const float4 wg1 = float4(kE2M1[(bg.x >> 16) & 15u], kE2M1[(bg.x >> 20) & 15u], kE2M1[(bg.x >> 24) & 15u], kE2M1[bg.x >> 28]);
                const float4 wg2 = float4(kE2M1[bg.y & 15u], kE2M1[(bg.y >> 4) & 15u], kE2M1[(bg.y >> 8) & 15u], kE2M1[(bg.y >> 12) & 15u]);
                const float4 wg3 = float4(kE2M1[(bg.y >> 16) & 15u], kE2M1[(bg.y >> 20) & 15u], kE2M1[(bg.y >> 24) & 15u], kE2M1[bg.y >> 28]);
                a0 = fma(e4m3_to_f32(s0p[b]) * outer, dot(wg0, x0) + dot(wg1, x1) + dot(wg2, x2) + dot(wg3, x3), a0);
            }
            if (h1) {
                const uint2 bg = q1p[b];
                const float4 wg0 = float4(kE2M1[bg.x & 15u], kE2M1[(bg.x >> 4) & 15u], kE2M1[(bg.x >> 8) & 15u], kE2M1[(bg.x >> 12) & 15u]);
                const float4 wg1 = float4(kE2M1[(bg.x >> 16) & 15u], kE2M1[(bg.x >> 20) & 15u], kE2M1[(bg.x >> 24) & 15u], kE2M1[bg.x >> 28]);
                const float4 wg2 = float4(kE2M1[bg.y & 15u], kE2M1[(bg.y >> 4) & 15u], kE2M1[(bg.y >> 8) & 15u], kE2M1[(bg.y >> 12) & 15u]);
                const float4 wg3 = float4(kE2M1[(bg.y >> 16) & 15u], kE2M1[(bg.y >> 20) & 15u], kE2M1[(bg.y >> 24) & 15u], kE2M1[bg.y >> 28]);
                a1 = fma(e4m3_to_f32(s1p[b]) * outer, dot(wg0, x0) + dot(wg1, x1) + dot(wg2, x2) + dot(wg3, x3), a1);
            }
            if (h2) {
                const uint2 bg = q2p[b];
                const float4 wg0 = float4(kE2M1[bg.x & 15u], kE2M1[(bg.x >> 4) & 15u], kE2M1[(bg.x >> 8) & 15u], kE2M1[(bg.x >> 12) & 15u]);
                const float4 wg1 = float4(kE2M1[(bg.x >> 16) & 15u], kE2M1[(bg.x >> 20) & 15u], kE2M1[(bg.x >> 24) & 15u], kE2M1[bg.x >> 28]);
                const float4 wg2 = float4(kE2M1[bg.y & 15u], kE2M1[(bg.y >> 4) & 15u], kE2M1[(bg.y >> 8) & 15u], kE2M1[(bg.y >> 12) & 15u]);
                const float4 wg3 = float4(kE2M1[(bg.y >> 16) & 15u], kE2M1[(bg.y >> 20) & 15u], kE2M1[(bg.y >> 24) & 15u], kE2M1[bg.y >> 28]);
                a2 = fma(e4m3_to_f32(s2p[b]) * outer, dot(wg0, x0) + dot(wg1, x1) + dot(wg2, x2) + dot(wg3, x3), a2);
            }
            if (h3) {
                const uint2 bg = q3p[b];
                const float4 wg0 = float4(kE2M1[bg.x & 15u], kE2M1[(bg.x >> 4) & 15u], kE2M1[(bg.x >> 8) & 15u], kE2M1[(bg.x >> 12) & 15u]);
                const float4 wg1 = float4(kE2M1[(bg.x >> 16) & 15u], kE2M1[(bg.x >> 20) & 15u], kE2M1[(bg.x >> 24) & 15u], kE2M1[bg.x >> 28]);
                const float4 wg2 = float4(kE2M1[bg.y & 15u], kE2M1[(bg.y >> 4) & 15u], kE2M1[(bg.y >> 8) & 15u], kE2M1[(bg.y >> 12) & 15u]);
                const float4 wg3 = float4(kE2M1[(bg.y >> 16) & 15u], kE2M1[(bg.y >> 20) & 15u], kE2M1[(bg.y >> 24) & 15u], kE2M1[bg.y >> 28]);
                a3 = fma(e4m3_to_f32(s3p[b]) * outer, dot(wg0, x0) + dot(wg1, x1) + dot(wg2, x2) + dot(wg3, x3), a3);
            }
        }
        const float v0s = simd_sum(a0);
        const float v1s = simd_sum(a1);
        const float v2s = simd_sum(a2);
        const float v3s = simd_sum(a3);
        device float* youtq = Yq;
        switch (P.out_idx[pi]) {
            case 0: youtq = Yq; break;
            case 1: youtq = Yk; break;
            case 2: youtq = Yv; break;
            case 3: youtq = Yr; break;
            case 4: youtq = Ysinks; break;
            case 5: youtq = Ygate; break;
            case 6: youtq = Yksc; break;
            default: youtq = Yvsc; break;
        }
        youtq = (device float*)((device uchar*)youtq + P.out_off[pi]);
        if (lane == 0) {
            youtq[row0] = v0s;
            if (h1) youtq[row0 + 1] = v1s;
            if (h2) youtq[row0 + 2] = v2s;
            if (h3) youtq[row0 + 3] = v3s;
        }
        return;
    }
    if (P.is_f32[pi] == 3u) {
        // I4G64S: lane unit = one 64-column group (32 payload bytes), two accumulators
        // accA/accB per row; same math as ink_linear_i4g64s_mv1 (format-owner kernel —
        // no bitwise replication target, correctness via epsilon harness + smoke).
        const int ng = K >> 6;
        const size_t plane_sz = (size_t)Np * ng * 2;
        device const half* scales = (device const half*)wbase;
        device const half* znegs  = (device const half*)(wbase + plane_sz);
        device const uchar* qbase = wbase + plane_sz * 2;
        const int Kp = K >> 1;
        device const uchar* r0p = qbase + (size_t)row0 * Kp;
        device const uchar* r1p = qbase + (size_t)(row0 + (h1 ? 1 : 0)) * Kp;
        device const uchar* r2p = qbase + (size_t)(row0 + (h2 ? 2 : 0)) * Kp;
        device const uchar* r3p = qbase + (size_t)(row0 + (h3 ? 3 : 0)) * Kp;
        device const float4* xp2 = (device const float4*)((device const float*)X + P.x_off4[pi]);
        float a0i = 0.f, b0i = 0.f, a1i = 0.f, b1i = 0.f, a2i = 0.f, b2i = 0.f, a3i = 0.f, b3i = 0.f;
        for (int g = int(lane); g < ng; g += 32) {
            const int x0i = g * 16;
            float xs = 0.0f;
            float4 xv[16];
            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                xv[t] = xp2[x0i + t];
                xs += xv[t].x + xv[t].y + xv[t].z + xv[t].w;
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const bool hr = (r == 0) || (r == 1 && h1) || (r == 2 && h2) || (r == 3 && h3);
                if (!hr) continue;
                device const uchar* rp = (r == 0) ? r0p : (r == 1) ? r1p : (r == 2) ? r2p : r3p;
                device const uint4* pp = (device const uint4*)(rp + g * 32);
                const uint4 u0 = pp[0], u1 = pp[1];
                const uint us[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
                float dq = 0.0f;
                #pragma unroll
                for (int wi = 0; wi < 8; ++wi) {
                    // SIMD nibble expansion: even cols = low nibbles of each byte,
                    // odd cols = high nibbles — 2x uchar4 extractions + widened fma,
                    // replacing 8 scalar shift/mask/cvt chains per uint32.
                    const uint ue = us[wi] & 0x0F0F0F0Fu;
                    const uint uo = (us[wi] >> 4) & 0x0F0F0F0Fu;
                    const uchar4 qbe = as_type<uchar4>(ue);
                    const uchar4 qbo = as_type<uchar4>(uo);
                    const float4 qe = float4(float(qbe.x), float(qbe.y), float(qbe.z), float(qbe.w));
                    const float4 qo = float4(float(qbo.x), float(qbo.y), float(qbo.z), float(qbo.w));
                    // column order within the 8-col tile: e0 o0 e1 o1 e2 o2 e3 o3
                    const float4 xe = float4(xv[wi * 2].x, xv[wi * 2].z, xv[wi * 2 + 1].x, xv[wi * 2 + 1].z);
                    const float4 xo = float4(xv[wi * 2].y, xv[wi * 2].w, xv[wi * 2 + 1].y, xv[wi * 2 + 1].w);
                    dq += dot(qe, xe) + dot(qo, xo);
                }
                const int row = row0 + r;
                const float sc = float(scales[(size_t)row * ng + g]);
                const float zn = float(znegs[(size_t)row * ng + g]);
                if (r == 0) { a0i += sc * dq; b0i += sc * zn * xs; }
                else if (r == 1) { a1i += sc * dq; b1i += sc * zn * xs; }
                else if (r == 2) { a2i += sc * dq; b2i += sc * zn * xs; }
                else { a3i += sc * dq; b3i += sc * zn * xs; }
            }
        }
        const float v0s = simd_sum(a0i) - simd_sum(b0i);
        const float v1s = simd_sum(a1i) - simd_sum(b1i);
        const float v2s = simd_sum(a2i) - simd_sum(b2i);
        const float v3s = simd_sum(a3i) - simd_sum(b3i);
        device float* youtq = Yq;
        switch (P.out_idx[pi]) {
            case 0: youtq = Yq; break;
            case 1: youtq = Yk; break;
            case 2: youtq = Yv; break;
            case 3: youtq = Yr; break;
            case 4: youtq = Ysinks; break;
            case 5: youtq = Ygate; break;
            case 6: youtq = Yksc; break;
            default: youtq = Yvsc; break;
        }
        youtq = (device float*)((device uchar*)youtq + P.out_off[pi]);
        if (lane == 0) {
            youtq[row0] = v0s;
            if (h1) youtq[row0 + 1] = v1s;
            if (h2) youtq[row0 + 2] = v2s;
            if (h3) youtq[row0 + 3] = v3s;
        }
        return;
    }
    if (P.is_f32[pi]) {
        // F32 layout: rows contiguous, row stride K floats.
        // Bit-exact replication of ink_linear_f32's M==1 accumulation order:
        // per-lane single chain acc += dot(w4[k], x4[k]) with k striding by 32.
        device const float4* w0p = (device const float4*)(wbase + (size_t)row0 * K * 4);
        device const float4* w1p = (device const float4*)(wbase + (size_t)(row0 + (h1 ? 1 : 0)) * K * 4);
        device const float4* w2p = (device const float4*)(wbase + (size_t)(row0 + (h2 ? 2 : 0)) * K * 4);
        device const float4* w3p = (device const float4*)(wbase + (size_t)(row0 + (h3 ? 3 : 0)) * K * 4);
        const int K4 = K >> 2;
        for (int k = int(lane); k < K4; k += 32) {
            const float4 xv = ((device const float4*)((device const float*)X + P.x_off4[pi]))[k];
            a0 += dot(w0p[k], xv);
            if (h1) a1 += dot(w1p[k], xv);
            if (h2) a2 += dot(w2p[k], xv);
            if (h3) a3 += dot(w3p[k], xv);
        }
    } else {
        // Q8_ROW layout: fp32 scale table [N] then int8 rows
        device const float* scales = (device const float*)wbase;
        device const uchar* qbase = wbase + (size_t)Np * 4;
        device const char4* w0p = (device const char4*)(qbase + (size_t)row0 * K);
        device const char4* w1p = (device const char4*)(qbase + (size_t)(row0 + (h1 ? 1 : 0)) * K);
        device const char4* w2p = (device const char4*)(qbase + (size_t)(row0 + (h2 ? 2 : 0)) * K);
        device const char4* w3p = (device const char4*)(qbase + (size_t)(row0 + (h3 ? 3 : 0)) * K);
        for (int k = int(lane); k < K16; k += 32) {
            const int k4 = k * 4;
            const float4 x0 = xp[k4], x1 = xp[k4 + 1], x2 = xp[k4 + 2], x3 = xp[k4 + 3];
            a0 += dot(float4(w0p[k4]), x0) + dot(float4(w0p[k4 + 1]), x1) + dot(float4(w0p[k4 + 2]), x2) + dot(float4(w0p[k4 + 3]), x3);
            if (h1) a1 += dot(float4(w1p[k4]), x0) + dot(float4(w1p[k4 + 1]), x1) + dot(float4(w1p[k4 + 2]), x2) + dot(float4(w1p[k4 + 3]), x3);
            if (h2) a2 += dot(float4(w2p[k4]), x0) + dot(float4(w2p[k4 + 1]), x1) + dot(float4(w2p[k4 + 2]), x2) + dot(float4(w2p[k4 + 3]), x3);
            if (h3) a3 += dot(float4(w3p[k4]), x0) + dot(float4(w3p[k4 + 1]), x1) + dot(float4(w3p[k4 + 2]), x2) + dot(float4(w3p[k4 + 3]), x3);
        }
        const float sc0 = scales[row0];
        const float sc1 = h1 ? scales[row0 + 1] : 0.0f;
        const float sc2 = h2 ? scales[row0 + 2] : 0.0f;
        const float sc3 = h3 ? scales[row0 + 3] : 0.0f;
        float v0s = simd_sum(a0) * sc0;
        float v1s = simd_sum(a1) * sc1;
        float v2s = simd_sum(a2) * sc2;
        float v3s = simd_sum(a3) * sc3;
        device float* youtq = Yq;
        switch (P.out_idx[pi]) {
            case 0: youtq = Yq; break;
            case 1: youtq = Yk; break;
            case 2: youtq = Yv; break;
            case 3: youtq = Yr; break;
            case 4: youtq = Ysinks; break;
            case 5: youtq = Ygate; break;
            case 6: youtq = Yksc; break;
            default: youtq = Yvsc; break;
        }
        youtq = (device float*)((device uchar*)youtq + P.out_off[pi]);
        if (lane == 0) {
            youtq[row0] = v0s;
            if (h1) youtq[row0 + 1] = v1s;
            if (h2) youtq[row0 + 2] = v2s;
            if (h3) youtq[row0 + 3] = v3s;
        }
        return;
    }
    const float v0 = simd_sum(a0);
    const float v1 = simd_sum(a1);
    const float v2 = simd_sum(a2);
    const float v3 = simd_sum(a3);
    device float* yout = Yq;
    switch (P.out_idx[pi]) {
        case 0: yout = Yq; break;
        case 1: yout = Yk; break;
        case 2: yout = Yv; break;
        case 3: yout = Yr; break;
        case 4: yout = Ysinks; break;
        case 5: yout = Ygate; break;
        case 6: yout = Yksc; break;
        default: yout = Yvsc; break;
    }
    yout = (device float*)((device uchar*)yout + P.out_off[pi]);
    if (lane == 0) {
        yout[row0] = v0;
        if (h1) yout[row0 + 1] = v1;
        if (h2) yout[row0 + 2] = v2;
        if (h3) yout[row0 + 3] = v3;
    }
}

// --- Fused attention projections for batched decode/verify rows, M in [2,8].
// Same flattened-row-space design as ink_attnproj_fused_mv1 above, but replicating the
// M>1 accumulation order of ink_linear_q8row_mv (Q8) and ink_linear_f32 (F32) EXACTLY:
//   * rows are processed in PAIRS (2 rows/simdgroup), never 4, matching q8row_mv;
//   * per-row accumulator chain: lane-strided loop k += 32 over float4 elements,
//     a[i] += dot(w4, x4) per batch row i, then simd_sum(a[i]) * row_scale;
//   * every output row r performs the identical fp32 operation sequence as the unfused
//     per-projection kernels, because the row's k-loop trip count, lane assignment, and
//     simd_sum reduction tree depend only on K (constant 2304) and the simdgroup width
//     (32) - never on the total flattened row count N. Concatenating projections along
//     the row axis therefore preserves bitwise results per row.
// Guards enforced host-side: all projection row counts multiples of 4 (so a row pair
// never straddles a projection boundary), cols == 2304, formats Q8_ROW/F32 only,
// one shared weight buffer, M in [2,8] (M==1 stays on the mv1 kernel).
kernel void ink_attnproj_fused_mv(
    device const uchar* W   [[buffer(0)]],
    device const float* X   [[buffer(1)]],
    device float* Yq        [[buffer(2)]],
    device float* Yk        [[buffer(3)]],
    device float* Yv        [[buffer(4)]],
    device float* Yr        [[buffer(5)]],
    device float* Ysinks    [[buffer(6)]],
    device float* Ygate     [[buffer(7)]],
    device float* Yksc      [[buffer(8)]],
    device float* Yvsc      [[buffer(9)]],
    constant InkAttnProjFusedParams& P [[buffer(10)]],
    constant int& x_stride  [[buffer(11)]],
    constant int& M         [[buffer(12)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    (void)x_stride;
    const uint sg = tid >> 5, lane = tid & 31;
    const int flat = int(tg) * 16 + int(sg) * 2;
    if (flat >= int(P.total_rows)) return;
    // rows within a pair never cross a projection boundary: every n_rows is a multiple
    // of 4 (host guard), and pairs start at even flat offsets.
    int pi = 0;
    while (pi + 1 < int(P.nproj) && flat >= int(P.rowbase[pi + 1])) ++pi;
    if (P.n_rows[pi] == 0) return;
    const int row0 = flat - int(P.rowbase[pi]);
    const uint Np = P.n_rows[pi];
    if (row0 >= int(Np)) return;
    const bool has1 = (row0 + 1) < int(Np);
    constexpr int K = 2304;
    device const uchar* wbase = W + P.w_off[pi];
    const int K4 = K >> 2;

    device float* yout = Yq;
    switch (P.out_idx[pi]) {
        case 0: yout = Yq; break;
        case 1: yout = Yk; break;
        case 2: yout = Yv; break;
        case 3: yout = Yr; break;
        case 4: yout = Ysinks; break;
        case 5: yout = Ygate; break;
        case 6: yout = Yksc; break;
        default: yout = Yvsc; break;
    }
    yout = (device float*)((device uchar*)yout + P.out_off[pi]);

    if (P.is_f32[pi] == 3u) {
        // I4G64S M<=8: mirrors ink_linear_i4g64s_mv — lane unit one 64-col group,
        // q nibbles shared across M rows, per-M x accumulation.
        const int ng = K >> 6;
        const size_t plane_sz = (size_t)Np * ng * 2;
        device const half* scales = (device const half*)wbase;
        device const half* znegs  = (device const half*)(wbase + plane_sz);
        device const uchar* qbase = wbase + plane_sz * 2;
        const int Kp = K >> 1;
        device const uchar* r0p = qbase + (size_t)row0 * Kp;
        device const uchar* r1p = qbase + (size_t)(row0 + (has1 ? 1 : 0)) * Kp;
        device const float* xin = X + P.x_off4[pi];
        float a0i[8], b0i[8], a1i[8], b1i[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) { a0i[i] = 0.f; b0i[i] = 0.f; a1i[i] = 0.f; b1i[i] = 0.f; }
        for (int g = int(lane); g < ng; g += 32) {
            device const uint4* p0 = (device const uint4*)(r0p + g * 32);
            device const uint4* p1 = (device const uint4*)(r1p + g * 32);
            const uint4 u00 = p0[0], u01 = p0[1];
            const uint4 u10 = p1[0], u11 = p1[1];
            const uint us0[8] = {u00.x, u00.y, u00.z, u00.w, u01.x, u01.y, u01.z, u01.w};
            const uint us1[8] = {u10.x, u10.y, u10.z, u10.w, u11.x, u11.y, u11.z, u11.w};
            for (int i = 0; i < M; ++i) {
                device const float4* xp2 = (device const float4*)(xin + (size_t)i * K);
                float xv4s[64];
                float xsum = 0.0f;
                #pragma unroll
                for (int t = 0; t < 16; ++t) {
                    const float4 x4 = xp2[g * 16 + t];
                    xv4s[t * 4 + 0] = x4.x; xv4s[t * 4 + 1] = x4.y;
                    xv4s[t * 4 + 2] = x4.z; xv4s[t * 4 + 3] = x4.w;
                    xsum += x4.x + x4.y + x4.z + x4.w;
                }
                float dq0i = 0.0f, dq1i = 0.0f;
                #pragma unroll
                for (int wi = 0; wi < 8; ++wi) {
                    #pragma unroll
                    for (int nib = 0; nib < 8; ++nib) {
                        const int col = wi * 8 + nib;
                        dq0i += float((us0[wi] >> (nib * 4)) & 15u) * xv4s[col];
                        if (has1) dq1i += float((us1[wi] >> (nib * 4)) & 15u) * xv4s[col];
                    }
                }
                const float sc0v = float(scales[(size_t)row0 * ng + g]);
                const float zn0v = float(znegs[(size_t)row0 * ng + g]);
                a0i[i] += sc0v * dq0i;
                b0i[i] += sc0v * zn0v * xsum;
                if (has1) {
                    const float sc1v = float(scales[(size_t)(row0 + 1) * ng + g]);
                    const float zn1v = float(znegs[(size_t)(row0 + 1) * ng + g]);
                    a1i[i] += sc1v * dq1i;
                    b1i[i] += sc1v * zn1v * xsum;
                }
            }
        }
        for (int i = 0; i < M; ++i) {
            const float v0 = simd_sum(a0i[i]) - simd_sum(b0i[i]);
            if (lane == 0) yout[(size_t)i * Np + row0] = v0;
            if (has1) {
                const float v1 = simd_sum(a1i[i]) - simd_sum(b1i[i]);
                if (lane == 0) yout[(size_t)i * Np + row0 + 1] = v1;
            }
        }
        return;
    }
    if (P.is_f32[pi]) {
        // F32: bit-exact replication of ink_linear_f32's M<=8 accumulation order.
        // Unfused kernel tiles M in chunks of 4, but for M<=8 the per-row chain
        // (lane-strided float4 dot accumulation + simd_sum) is identical either way:
        // chunking only reorders WHICH rows a threadgroup computes, never the fp32
        // op sequence inside one output element.
        device const float4* w0p = (device const float4*)(wbase + (size_t)row0 * K * 4);
        device const float4* w1p = (device const float4*)(wbase + (size_t)(row0 + (has1 ? 1 : 0)) * K * 4);
        device const float* xin = X + P.x_off4[pi];
        float a0[8] = {0,0,0,0,0,0,0,0}, a1[8] = {0,0,0,0,0,0,0,0};
        for (int k = int(lane); k < K4; k += 32) {
            const float4 wv0 = w0p[k];
            const float4 wv1 = has1 ? w1p[k] : float4(0.f);
            #pragma unroll 8
            for (int i = 0; i < M; ++i) {
                const float4 xv = ((device const float4*)(xin + (size_t)i * K))[k];
                a0[i] += dot(wv0, xv);
                if (has1) a1[i] += dot(wv1, xv);
            }
        }
        for (int i = 0; i < M; ++i) {
            const float v0 = simd_sum(a0[i]);
            if (lane == 0) yout[(size_t)i * Np + row0] = v0;
            if (has1) {
                const float v1 = simd_sum(a1[i]);
                if (lane == 0) yout[(size_t)i * Np + row0 + 1] = v1;
            }
        }
        return;
    }

    // Q8_ROW: bit-exact replication of ink_linear_q8row_mv's M<=8 path.
    device const float* scales = (device const float*)wbase;
    const float sc0 = scales[row0];
    const float sc1 = has1 ? scales[row0 + 1] : 0.0f;
    device const uchar* qbase = wbase + (size_t)Np * 4;
    device const char4* q0p = (device const char4*)(qbase + (size_t)row0 * K);
    device const char4* q1p = (device const char4*)(qbase + (size_t)(row0 + (has1 ? 1 : 0)) * K);
    device const float* xin = X + P.x_off4[pi];
    float a0[8] = {0,0,0,0,0,0,0,0}, a1[8] = {0,0,0,0,0,0,0,0};
    for (int k = int(lane); k < K4; k += 32) {
        const float4 w0 = float4(q0p[k]);
        const float4 w1 = has1 ? float4(q1p[k]) : float4(0.f);
        #pragma unroll 8
        for (int i = 0; i < M; ++i) {
            const float4 xv = ((device const float4*)(xin + (size_t)i * K))[k];
            a0[i] += dot(w0, xv);
            if (has1) a1[i] += dot(w1, xv);
        }
    }
    for (int i = 0; i < M; ++i) {
        const float v0 = simd_sum(a0[i]) * sc0;
        if (lane == 0) yout[(size_t)i * Np + row0] = v0;
        if (has1) {
            const float v1 = simd_sum(a1[i]) * sc1;
            if (lane == 0) yout[(size_t)i * Np + row0 + 1] = v1;
        }
    }
}

// ============================================================================
// Fused attention projections with RMSNorm folded into the x read side
// (INK_RMSFUSE_ATTN). X is the PRE-norm activation buffer (b_cat slots in
// production), XN the post-norm output buffer (b_in3 slots). Bitwise contract
// vs the unfused ink_rms_norm + projection sequence:
//   1. inv replication: the Phase-A reduction copies ink_rms_norm's fp32 op
//      sequence verbatim - per-thread stride-256 partial ss, simd_sum partials,
//      lane-0 writes sh[8], the same ordered nw-loop sum, the same
//      rsqrt(sum/2304 + 1e-6) - so inv is bit-identical for every (slot, row).
//   2. Elementwise phase: every consumed x element is computed as
//      (x * inv) * nw[d], the identical left-to-right multiply sequence of
//      ink_rms_norm's write phase, and MSL is compiled with safe math
//      (no reassociation), so each y element carries the identical fp32
//      rounding the unfused kernel materializes in b_in3.
//   3. The dot loops below are copies of ink_attnproj_fused_mv1/_mv with the
//      x4 loads replaced by these y values - same per-lane k order, same
//      dot()/fma structure, same simd_sum trees, same scales application.
//   4. y elements are additionally written to XN at the same (slot,row,d)
//      addresses ink_rms_norm writes, so every downstream consumer of b_in3
//      observes bit-identical content. Within one threadgroup each (row,d) is
//      owned by exactly one lane in each format branch (k = lane + 32j covers
//      2304 floats exactly once), and across threadgroups the writes are the
//      same bits, so concurrent replication is benign.
// X slot blocks are [M, 2304]-contiguous with the SAME offsets as XN
// (production: b_cat slots rewritten in-place by the controller gain/forget
// kernel), so slot = x_off4/(M*2304) also indexes XN.
// ============================================================================

static inline float apf_tg_sum(float v, threadgroup float* sh, uint tid) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31u) == 0u) sh[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = 0.0f;
    for (uint i = 0; i < 8; ++i) r += sh[i];
    return r;
}

// Phase A shared by both fused-norm kernels: replicate ink_rms_norm's reduction
// for every (slot s, row i) pair, s in 0..2, i in 0..M-1. Must run before ANY
// thread exits (uniform control flow across the threadgroup).
#define APF_NORM_PHASE                                                           \
    threadgroup float sh[8];                                                     \
    threadgroup float inv_s[24];                                                 \
    const int xstride_row = M * 2304;                                            \
    for (int s = 0; s < 3; ++s) {                                                \
        for (int i = 0; i < M; ++i) {                                            \
            device const float* xr = X + (size_t)s * xstride_row + (size_t)i * 2304; \
            float ss = 0.0f;                                                     \
            for (uint d = tid; d < 2304u; d += 256) {                            \
                const float v = xr[d];                                           \
                ss += v * v;                                                     \
            }                                                                    \
            const float tot = apf_tg_sum(ss, sh, tid);                           \
            if (tid == 0) inv_s[s * 8 + i] = rsqrt(tot / float(2304) + 1e-6f);   \
        }                                                                        \
    }                                                                            \
    threadgroup_barrier(mem_flags::mem_threadgroup);

// Compute one normed element exactly as ink_rms_norm writes it, and mirror the
// write into XN. xp/xnw point at element 0 of the same (slot,row) in X and XN.
static inline float apf_y(device const float* xp, device float* xnw, int d,
                          float inv, device const float* nw) {
    const float yv = (xp[d] * inv) * nw[d];
    xnw[d] = yv;
    return yv;
}
#define APF_Y(xp, xnw, d, inv, nw) apf_y(xp, xnw, d, inv, nw)

kernel void ink_attnproj_fused_norm_mv1(
    device const uchar* W   [[buffer(0)]],
    device const float* X   [[buffer(1)]],
    device float* Yq        [[buffer(2)]],
    device float* Yk        [[buffer(3)]],
    device float* Yv        [[buffer(4)]],
    device float* Yr        [[buffer(5)]],
    device float* Ysinks    [[buffer(6)]],
    device float* Ygate     [[buffer(7)]],
    device float* Yksc      [[buffer(8)]],
    device float* Yvsc      [[buffer(9)]],
    constant InkAttnProjFusedParams& P [[buffer(10)]],
    constant int& x_stride  [[buffer(11)]],
    device float* XN        [[buffer(12)]],
    device const float* NW0 [[buffer(13)]],
    device const float* NW1 [[buffer(14)]],
    device const float* NW2 [[buffer(15)]],
    constant int& M         [[buffer(16)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    (void)x_stride;
    APF_NORM_PHASE
    const uint sg = tid >> 5, lane = tid & 31;
    const int flat = int(tg) * 32 + int(sg) * 4;
    if (flat >= int(P.total_rows)) return;
    int pi = 0;
    while (pi + 1 < int(P.nproj) && flat >= int(P.rowbase[pi + 1])) ++pi;
    if (P.n_rows[pi] == 0) return;
    const int row0 = flat - int(P.rowbase[pi]);
    const uint Np = P.n_rows[pi];
    if (row0 >= int(Np)) return;
    const bool h1 = (row0 + 1) < int(Np), h2 = (row0 + 2) < int(Np), h3 = (row0 + 3) < int(Np);
    constexpr int K = 2304;
    device const uchar* wbase = W + P.w_off[pi];
    device const float* xp  = X  + P.x_off4[pi];
    device float*       xnw = XN + P.x_off4[pi];
    const int xslot = int(P.x_off4[pi] / (uint)xstride_row);
    const float inv = inv_s[xslot * 8];
    device const float* nw = (xslot == 0) ? NW0 : ((xslot == 1) ? NW1 : NW2);
    const int K16 = K >> 4;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (P.is_f32[pi] == 2u) {
        // SF4 (NVFP4): same math as ink_attnproj_fused_mv1's SF4 branch with
        // normed x elements replacing the raw x4 loads.
        device const float* hdr = (device const float*)wbase;
        const float outer = hdr[0] / hdr[1];
        const int Kc = K >> 1, Ks = K >> 4;
        device const uchar* p_base = wbase + 16;
        device const uchar* s_base = p_base + (size_t)Np * Kc;
        device const uint2* q0p = (device const uint2*)(p_base + (size_t)row0 * Kc);
        device const uint2* q1p = (device const uint2*)(p_base + (size_t)(row0 + (h1 ? 1 : 0)) * Kc);
        device const uint2* q2p = (device const uint2*)(p_base + (size_t)(row0 + (h2 ? 2 : 0)) * Kc);
        device const uint2* q3p = (device const uint2*)(p_base + (size_t)(row0 + (h3 ? 3 : 0)) * Kc);
        device const uchar* s0p = s_base + (size_t)row0 * Ks;
        device const uchar* s1p = s_base + (size_t)(row0 + (h1 ? 1 : 0)) * Ks;
        device const uchar* s2p = s_base + (size_t)(row0 + (h2 ? 2 : 0)) * Ks;
        device const uchar* s3p = s_base + (size_t)(row0 + (h3 ? 3 : 0)) * Ks;
        for (int b = int(lane); b < Ks; b += 32) {
            const float4 x0 = float4(APF_Y(xp, xnw, b * 16 + 0, inv, nw),  APF_Y(xp, xnw, b * 16 + 1, inv, nw),
                                     APF_Y(xp, xnw, b * 16 + 2, inv, nw),  APF_Y(xp, xnw, b * 16 + 3, inv, nw));
            const float4 x1 = float4(APF_Y(xp, xnw, b * 16 + 4, inv, nw),  APF_Y(xp, xnw, b * 16 + 5, inv, nw),
                                     APF_Y(xp, xnw, b * 16 + 6, inv, nw),  APF_Y(xp, xnw, b * 16 + 7, inv, nw));
            const float4 x2 = float4(APF_Y(xp, xnw, b * 16 + 8, inv, nw),  APF_Y(xp, xnw, b * 16 + 9, inv, nw),
                                     APF_Y(xp, xnw, b * 16 + 10, inv, nw), APF_Y(xp, xnw, b * 16 + 11, inv, nw));
            const float4 x3 = float4(APF_Y(xp, xnw, b * 16 + 12, inv, nw), APF_Y(xp, xnw, b * 16 + 13, inv, nw),
                                     APF_Y(xp, xnw, b * 16 + 14, inv, nw), APF_Y(xp, xnw, b * 16 + 15, inv, nw));
            {
                const uint2 bg = q0p[b];
                const float4 wg0 = float4(kE2M1[bg.x & 15u], kE2M1[(bg.x >> 4) & 15u], kE2M1[(bg.x >> 8) & 15u], kE2M1[(bg.x >> 12) & 15u]);
                const float4 wg1 = float4(kE2M1[(bg.x >> 16) & 15u], kE2M1[(bg.x >> 20) & 15u], kE2M1[(bg.x >> 24) & 15u], kE2M1[bg.x >> 28]);
                const float4 wg2 = float4(kE2M1[bg.y & 15u], kE2M1[(bg.y >> 4) & 15u], kE2M1[(bg.y >> 8) & 15u], kE2M1[(bg.y >> 12) & 15u]);
                const float4 wg3 = float4(kE2M1[(bg.y >> 16) & 15u], kE2M1[(bg.y >> 20) & 15u], kE2M1[(bg.y >> 24) & 15u], kE2M1[bg.y >> 28]);
                a0 = fma(e4m3_to_f32(s0p[b]) * outer, dot(wg0, x0) + dot(wg1, x1) + dot(wg2, x2) + dot(wg3, x3), a0);
            }
            if (h1) {
                const uint2 bg = q1p[b];
                const float4 wg0 = float4(kE2M1[bg.x & 15u], kE2M1[(bg.x >> 4) & 15u], kE2M1[(bg.x >> 8) & 15u], kE2M1[(bg.x >> 12) & 15u]);
                const float4 wg1 = float4(kE2M1[(bg.x >> 16) & 15u], kE2M1[(bg.x >> 20) & 15u], kE2M1[(bg.x >> 24) & 15u], kE2M1[bg.x >> 28]);
                const float4 wg2 = float4(kE2M1[bg.y & 15u], kE2M1[(bg.y >> 4) & 15u], kE2M1[(bg.y >> 8) & 15u], kE2M1[(bg.y >> 12) & 15u]);
                const float4 wg3 = float4(kE2M1[(bg.y >> 16) & 15u], kE2M1[(bg.y >> 20) & 15u], kE2M1[(bg.y >> 24) & 15u], kE2M1[bg.y >> 28]);
                a1 = fma(e4m3_to_f32(s1p[b]) * outer, dot(wg0, x0) + dot(wg1, x1) + dot(wg2, x2) + dot(wg3, x3), a1);
            }
            if (h2) {
                const uint2 bg = q2p[b];
                const float4 wg0 = float4(kE2M1[bg.x & 15u], kE2M1[(bg.x >> 4) & 15u], kE2M1[(bg.x >> 8) & 15u], kE2M1[(bg.x >> 12) & 15u]);
                const float4 wg1 = float4(kE2M1[(bg.x >> 16) & 15u], kE2M1[(bg.x >> 20) & 15u], kE2M1[(bg.x >> 24) & 15u], kE2M1[bg.x >> 28]);
                const float4 wg2 = float4(kE2M1[bg.y & 15u], kE2M1[(bg.y >> 4) & 15u], kE2M1[(bg.y >> 8) & 15u], kE2M1[(bg.y >> 12) & 15u]);
                const float4 wg3 = float4(kE2M1[(bg.y >> 16) & 15u], kE2M1[(bg.y >> 20) & 15u], kE2M1[(bg.y >> 24) & 15u], kE2M1[bg.y >> 28]);
                a2 = fma(e4m3_to_f32(s2p[b]) * outer, dot(wg0, x0) + dot(wg1, x1) + dot(wg2, x2) + dot(wg3, x3), a2);
            }
            if (h3) {
                const uint2 bg = q3p[b];
                const float4 wg0 = float4(kE2M1[bg.x & 15u], kE2M1[(bg.x >> 4) & 15u], kE2M1[(bg.x >> 8) & 15u], kE2M1[(bg.x >> 12) & 15u]);
                const float4 wg1 = float4(kE2M1[(bg.x >> 16) & 15u], kE2M1[(bg.x >> 20) & 15u], kE2M1[(bg.x >> 24) & 15u], kE2M1[bg.x >> 28]);
                const float4 wg2 = float4(kE2M1[bg.y & 15u], kE2M1[(bg.y >> 4) & 15u], kE2M1[(bg.y >> 8) & 15u], kE2M1[(bg.y >> 12) & 15u]);
                const float4 wg3 = float4(kE2M1[(bg.y >> 16) & 15u], kE2M1[(bg.y >> 20) & 15u], kE2M1[(bg.y >> 24) & 15u], kE2M1[bg.y >> 28]);
                a3 = fma(e4m3_to_f32(s3p[b]) * outer, dot(wg0, x0) + dot(wg1, x1) + dot(wg2, x2) + dot(wg3, x3), a3);
            }
        }
        const float v0s = simd_sum(a0);
        const float v1s = simd_sum(a1);
        const float v2s = simd_sum(a2);
        const float v3s = simd_sum(a3);
        device float* youtq = Yq;
        switch (P.out_idx[pi]) {
            case 0: youtq = Yq; break;
            case 1: youtq = Yk; break;
            case 2: youtq = Yv; break;
            case 3: youtq = Yr; break;
            case 4: youtq = Ysinks; break;
            case 5: youtq = Ygate; break;
            case 6: youtq = Yksc; break;
            default: youtq = Yvsc; break;
        }
        youtq = (device float*)((device uchar*)youtq + P.out_off[pi]);
        if (lane == 0) {
            youtq[row0] = v0s;
            if (h1) youtq[row0 + 1] = v1s;
            if (h2) youtq[row0 + 2] = v2s;
            if (h3) youtq[row0 + 3] = v3s;
        }
        return;
    }
    if (P.is_f32[pi]) {
        // F32 layout: same lane-strided single-chain accumulation as the
        // unfused ink_attnproj_fused_mv1 F32 branch, normed x elements.
        device const float4* w0p = (device const float4*)(wbase + (size_t)row0 * K * 4);
        device const float4* w1p = (device const float4*)(wbase + (size_t)(row0 + (h1 ? 1 : 0)) * K * 4);
        device const float4* w2p = (device const float4*)(wbase + (size_t)(row0 + (h2 ? 2 : 0)) * K * 4);
        device const float4* w3p = (device const float4*)(wbase + (size_t)(row0 + (h3 ? 3 : 0)) * K * 4);
        const int K4 = K >> 2;
        for (int k = int(lane); k < K4; k += 32) {
            const int e = k * 4;
            const float4 xv = float4(APF_Y(xp, xnw, e + 0, inv, nw), APF_Y(xp, xnw, e + 1, inv, nw),
                                     APF_Y(xp, xnw, e + 2, inv, nw), APF_Y(xp, xnw, e + 3, inv, nw));
            a0 += dot(w0p[k], xv);
            if (h1) a1 += dot(w1p[k], xv);
            if (h2) a2 += dot(w2p[k], xv);
            if (h3) a3 += dot(w3p[k], xv);
        }
    } else {
        // Q8_ROW layout.
        device const float* scales = (device const float*)wbase;
        device const uchar* qbase = wbase + (size_t)Np * 4;
        device const char4* w0p = (device const char4*)(qbase + (size_t)row0 * K);
        device const char4* w1p = (device const char4*)(qbase + (size_t)(row0 + (h1 ? 1 : 0)) * K);
        device const char4* w2p = (device const char4*)(qbase + (size_t)(row0 + (h2 ? 2 : 0)) * K);
        device const char4* w3p = (device const char4*)(qbase + (size_t)(row0 + (h3 ? 3 : 0)) * K);
        for (int k = int(lane); k < K16; k += 32) {
            const int k4 = k * 4;
            const float4 x0 = float4(APF_Y(xp, xnw, k4 * 4 + 0, inv, nw),  APF_Y(xp, xnw, k4 * 4 + 1, inv, nw),
                                     APF_Y(xp, xnw, k4 * 4 + 2, inv, nw),  APF_Y(xp, xnw, k4 * 4 + 3, inv, nw));
            const float4 x1 = float4(APF_Y(xp, xnw, k4 * 4 + 4, inv, nw),  APF_Y(xp, xnw, k4 * 4 + 5, inv, nw),
                                     APF_Y(xp, xnw, k4 * 4 + 6, inv, nw),  APF_Y(xp, xnw, k4 * 4 + 7, inv, nw));
            const float4 x2 = float4(APF_Y(xp, xnw, k4 * 4 + 8, inv, nw),  APF_Y(xp, xnw, k4 * 4 + 9, inv, nw),
                                     APF_Y(xp, xnw, k4 * 4 + 10, inv, nw), APF_Y(xp, xnw, k4 * 4 + 11, inv, nw));
            const float4 x3 = float4(APF_Y(xp, xnw, k4 * 4 + 12, inv, nw), APF_Y(xp, xnw, k4 * 4 + 13, inv, nw),
                                     APF_Y(xp, xnw, k4 * 4 + 14, inv, nw), APF_Y(xp, xnw, k4 * 4 + 15, inv, nw));
            a0 += dot(float4(w0p[k4]), x0) + dot(float4(w0p[k4 + 1]), x1) + dot(float4(w0p[k4 + 2]), x2) + dot(float4(w0p[k4 + 3]), x3);
            if (h1) a1 += dot(float4(w1p[k4]), x0) + dot(float4(w1p[k4 + 1]), x1) + dot(float4(w1p[k4 + 2]), x2) + dot(float4(w1p[k4 + 3]), x3);
            if (h2) a2 += dot(float4(w2p[k4]), x0) + dot(float4(w2p[k4 + 1]), x1) + dot(float4(w2p[k4 + 2]), x2) + dot(float4(w2p[k4 + 3]), x3);
            if (h3) a3 += dot(float4(w3p[k4]), x0) + dot(float4(w3p[k4 + 1]), x1) + dot(float4(w3p[k4 + 2]), x2) + dot(float4(w3p[k4 + 3]), x3);
        }
        const float sc0 = scales[row0];
        const float sc1 = h1 ? scales[row0 + 1] : 0.0f;
        const float sc2 = h2 ? scales[row0 + 2] : 0.0f;
        const float sc3 = h3 ? scales[row0 + 3] : 0.0f;
        float v0s = simd_sum(a0) * sc0;
        float v1s = simd_sum(a1) * sc1;
        float v2s = simd_sum(a2) * sc2;
        float v3s = simd_sum(a3) * sc3;
        device float* youtq = Yq;
        switch (P.out_idx[pi]) {
            case 0: youtq = Yq; break;
            case 1: youtq = Yk; break;
            case 2: youtq = Yv; break;
            case 3: youtq = Yr; break;
            case 4: youtq = Ysinks; break;
            case 5: youtq = Ygate; break;
            case 6: youtq = Yksc; break;
            default: youtq = Yvsc; break;
        }
        youtq = (device float*)((device uchar*)youtq + P.out_off[pi]);
        if (lane == 0) {
            youtq[row0] = v0s;
            if (h1) youtq[row0 + 1] = v1s;
            if (h2) youtq[row0 + 2] = v2s;
            if (h3) youtq[row0 + 3] = v3s;
        }
        return;
    }
    const float v0 = simd_sum(a0);
    const float v1 = simd_sum(a1);
    const float v2 = simd_sum(a2);
    const float v3 = simd_sum(a3);
    device float* yout = Yq;
    switch (P.out_idx[pi]) {
        case 0: yout = Yq; break;
        case 1: yout = Yk; break;
        case 2: yout = Yv; break;
        case 3: yout = Yr; break;
        case 4: yout = Ysinks; break;
        case 5: yout = Ygate; break;
        case 6: yout = Yksc; break;
        default: yout = Yvsc; break;
    }
    yout = (device float*)((device uchar*)yout + P.out_off[pi]);
    if (lane == 0) {
        yout[row0] = v0;
        if (h1) yout[row0 + 1] = v1;
        if (h2) yout[row0 + 2] = v2;
        if (h3) yout[row0 + 3] = v3;
    }
}

// Batched fused-norm variant for M in [2,8]: row pairs per simdgroup, x rows
// strided by K floats inside each slot block. Bitwise contract identical to
// ink_attnproj_fused_norm_mv1 (see the file-top comment block).
kernel void ink_attnproj_fused_norm_mv(
    device const uchar* W   [[buffer(0)]],
    device const float* X   [[buffer(1)]],
    device float* Yq        [[buffer(2)]],
    device float* Yk        [[buffer(3)]],
    device float* Yv        [[buffer(4)]],
    device float* Yr        [[buffer(5)]],
    device float* Ysinks    [[buffer(6)]],
    device float* Ygate     [[buffer(7)]],
    device float* Yksc      [[buffer(8)]],
    device float* Yvsc      [[buffer(9)]],
    constant InkAttnProjFusedParams& P [[buffer(10)]],
    constant int& x_stride  [[buffer(11)]],
    constant int& M         [[buffer(12)]],
    device float* XN        [[buffer(13)]],
    device const float* NW0 [[buffer(14)]],
    device const float* NW1 [[buffer(15)]],
    device const float* NW2 [[buffer(16)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    (void)x_stride;
    APF_NORM_PHASE
    const uint sg = tid >> 5, lane = tid & 31;
    const int flat = int(tg) * 16 + int(sg) * 2;
    if (flat >= int(P.total_rows)) return;
    int pi = 0;
    while (pi + 1 < int(P.nproj) && flat >= int(P.rowbase[pi + 1])) ++pi;
    if (P.n_rows[pi] == 0) return;
    const int row0 = flat - int(P.rowbase[pi]);
    const uint Np = P.n_rows[pi];
    if (row0 >= int(Np)) return;
    const bool has1 = (row0 + 1) < int(Np);
    constexpr int K = 2304;
    device const uchar* wbase = W + P.w_off[pi];
    const int K4 = K >> 2;
    device const float* xin  = X  + P.x_off4[pi];
    device float*       xinw = XN + P.x_off4[pi];
    const int xslot = int(P.x_off4[pi] / (uint)xstride_row);
    device const float* nw = (xslot == 0) ? NW0 : ((xslot == 1) ? NW1 : NW2);

    device float* yout = Yq;
    switch (P.out_idx[pi]) {
        case 0: yout = Yq; break;
        case 1: yout = Yk; break;
        case 2: yout = Yv; break;
        case 3: yout = Yr; break;
        case 4: yout = Ysinks; break;
        case 5: yout = Ygate; break;
        case 6: yout = Yksc; break;
        default: yout = Yvsc; break;
    }
    yout = (device float*)((device uchar*)yout + P.out_off[pi]);

    if (P.is_f32[pi]) {
        device const float4* w0p = (device const float4*)(wbase + (size_t)row0 * K * 4);
        device const float4* w1p = (device const float4*)(wbase + (size_t)(row0 + (has1 ? 1 : 0)) * K * 4);
        float a0[8] = {0,0,0,0,0,0,0,0}, a1[8] = {0,0,0,0,0,0,0,0};
        for (int k = int(lane); k < K4; k += 32) {
            const int e = k * 4;
            const float4 wv0 = w0p[k];
            const float4 wv1 = has1 ? w1p[k] : float4(0.f);
            #pragma unroll 8
            for (int i = 0; i < M; ++i) {
                device const float* xr  = xin  + (size_t)i * K;
                device float*       xrw = xinw + (size_t)i * K;
                const float invi = inv_s[xslot * 8 + i];
                const float4 xv = float4(APF_Y(xr, xrw, e + 0, invi, nw), APF_Y(xr, xrw, e + 1, invi, nw),
                                         APF_Y(xr, xrw, e + 2, invi, nw), APF_Y(xr, xrw, e + 3, invi, nw));
                a0[i] += dot(wv0, xv);
                if (has1) a1[i] += dot(wv1, xv);
            }
        }
        for (int i = 0; i < M; ++i) {
            const float v0 = simd_sum(a0[i]);
            if (lane == 0) yout[(size_t)i * Np + row0] = v0;
            if (has1) {
                const float v1 = simd_sum(a1[i]);
                if (lane == 0) yout[(size_t)i * Np + row0 + 1] = v1;
            }
        }
        return;
    }

    // Q8_ROW.
    device const float* scales = (device const float*)wbase;
    const float sc0 = scales[row0];
    const float sc1 = has1 ? scales[row0 + 1] : 0.0f;
    device const uchar* qbase = wbase + (size_t)Np * 4;
    device const char4* q0p = (device const char4*)(qbase + (size_t)row0 * K);
    device const char4* q1p = (device const char4*)(qbase + (size_t)(row0 + (has1 ? 1 : 0)) * K);
    float a0[8] = {0,0,0,0,0,0,0,0}, a1[8] = {0,0,0,0,0,0,0,0};
    for (int k = int(lane); k < K4; k += 32) {
        const int e = k * 4;
        const float4 w0 = float4(q0p[k]);
        const float4 w1 = has1 ? float4(q1p[k]) : float4(0.f);
        #pragma unroll 8
        for (int i = 0; i < M; ++i) {
            device const float* xr  = xin  + (size_t)i * K;
            device float*       xrw = xinw + (size_t)i * K;
            const float invi = inv_s[xslot * 8 + i];
            const float4 xv = float4(APF_Y(xr, xrw, e + 0, invi, nw), APF_Y(xr, xrw, e + 1, invi, nw),
                                     APF_Y(xr, xrw, e + 2, invi, nw), APF_Y(xr, xrw, e + 3, invi, nw));
            a0[i] += dot(w0, xv);
            if (has1) a1[i] += dot(w1, xv);
        }
    }
    for (int i = 0; i < M; ++i) {
        const float v0 = simd_sum(a0[i]) * sc0;
        if (lane == 0) yout[(size_t)i * Np + row0] = v0;
        if (has1) {
            const float v1 = simd_sum(a1[i]) * sc1;
            if (lane == 0) yout[(size_t)i * Np + row0 + 1] = v1;
        }
    }
}

kernel void ink_linear_q8row_mv(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant int& N       [[buffer(3)]],
    constant int& K       [[buffer(4)]],
    constant int& M       [[buffer(5)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5, lane = tid & 31;
    const int row0 = int(tg) * 16 + int(sg) * 2;
    if (row0 >= N) return;
    const bool has1 = (row0 + 1) < N;
    device const float* scales = (device const float*)W;
    const float sc0 = scales[row0];
    const float sc1 = has1 ? scales[row0 + 1] : 0.0f;
    device const char4* q0p = (device const char4*)(W + (size_t)N * 4 + (size_t)row0 * K);
    device const char4* q1p = (device const char4*)(W + (size_t)N * 4 + (size_t)(row0 + (has1 ? 1 : 0)) * K);
    const int K4 = K >> 2;

    if (M == 1) {
        float a0 = 0.0f, a1 = 0.0f;
        device const float4* xp = (device const float4*)X;
        for (int k = int(lane); k < K4; k += 32) {
            const float4 xv = xp[k];
            a0 += dot(float4(q0p[k]), xv);
            if (has1) a1 += dot(float4(q1p[k]), xv);
        }
        const float v0 = simd_sum(a0) * sc0;
        if (lane == 0) Y[row0] = v0;
        if (has1) {
            const float v1 = simd_sum(a1) * sc1;
            if (lane == 0) Y[row0 + 1] = v1;
        }
        return;
    }

    if (M == 8 && has1) {
        float a0[8] = {0,0,0,0,0,0,0,0}, a1[8] = {0,0,0,0,0,0,0,0};
        for (int k = int(lane); k < K4; k += 32) {
            const float4 w0 = float4(q0p[k]);
            const float4 w1 = float4(q1p[k]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 xv = ((device const float4*)(X + (size_t)i * K))[k];
                a0[i] += dot(w0, xv);
                a1[i] += dot(w1, xv);
            }
        }
        for (int i = 0; i < 8; ++i) {
            const float v0 = simd_sum(a0[i]) * sc0;
            if (lane == 0) Y[(size_t)i * N + row0] = v0;
            {
                const float v1 = simd_sum(a1[i]) * sc1;
                if (lane == 0) Y[(size_t)i * N + row0 + 1] = v1;
            }
        }
        return;
    }
    if (M <= 8) {
        float a0[8] = {0,0,0,0,0,0,0,0}, a1[8] = {0,0,0,0,0,0,0,0};
        for (int k = int(lane); k < K4; k += 32) {
            const float4 w0 = float4(q0p[k]);
            const float4 w1 = has1 ? float4(q1p[k]) : float4(0.f);
            #pragma unroll 8
            for (int i = 0; i < M; ++i) {
                const float4 xv = ((device const float4*)(X + (size_t)i * K))[k];
                a0[i] += dot(w0, xv);
                if (has1) a1[i] += dot(w1, xv);
            }
        }
        for (int i = 0; i < M; ++i) {
            const float v0 = simd_sum(a0[i]) * sc0;
            if (lane == 0) Y[(size_t)i * N + row0] = v0;
            if (has1) {
                const float v1 = simd_sum(a1[i]) * sc1;
                if (lane == 0) Y[(size_t)i * N + row0 + 1] = v1;
            }
        }
        return;
    }

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mm = min(4, M - m0);
        float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0};
        for (int k = int(lane); k < K4; k += 32) {
            const float4 w0 = float4(q0p[k]);
            const float4 w1 = has1 ? float4(q1p[k]) : float4(0.f);
            for (int i = 0; i < mm; ++i) {
                const float4 xv = ((device const float4*)(X + (size_t)(m0 + i) * K))[k];
                a0[i] += dot(w0, xv);
                if (has1) a1[i] += dot(w1, xv);
            }
        }
        for (int i = 0; i < mm; ++i) {
            const float v0 = simd_sum(a0[i]) * sc0;
            if (lane == 0) Y[(size_t)(m0 + i) * N + row0] = v0;
            if (has1) {
                const float v1 = simd_sum(a1[i]) * sc1;
                if (lane == 0) Y[(size_t)(m0 + i) * N + row0 + 1] = v1;
            }
        }
    }
}

// --- Q8_ROW simdgroup_matrix 8x8 GEMM for M > 8
kernel void ink_linear_q8row_mm(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant int& N       [[buffer(3)]],
    constant int& K       [[buffer(4)]],
    constant int& M       [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half sA[32 * 32];
    threadgroup half sB[64 * 32];
    const int m0 = int(tgp.y) * 32, n0 = int(tgp.x) * 64;
    if (m0 >= M || n0 >= N) return;
    device const float* scales = (device const float*)W;
    device const char* qw = (device const char*)(W + (size_t)N * 4);
    const int sgm = int(sg >> 2), sgn = int(sg & 3u);
    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < K; k0 += 32) {
        for (uint idx = tid * 4; idx < 32 * 32; idx += 256 * 4) {
            const int r = int(idx >> 5), c = int(idx & 31u), gm = m0 + r;
            if (gm < M && k0 + c + 3 < K)
                *((threadgroup half4*)(sA + r * 32 + c)) = half4(*((device const float4*)(X + (size_t)gm * K + k0 + c)));
            else
                for (int u = 0; u < 4; ++u) sA[r * 32 + c + u] = (gm < M && k0 + c + u < K) ? half(X[(size_t)gm * K + k0 + c + u]) : half(0.0h);
        }
        for (uint idx = tid * 4; idx < 64 * 32; idx += 256 * 4) {
            const int r = int(idx >> 5), c = int(idx & 31u), gn = n0 + r;
            if (gn < N && k0 + c + 3 < K)
                *((threadgroup half4*)(sB + r * 32 + c)) = half4(float4(*((device const char4*)(qw + (size_t)gn * K + k0 + c))));
            else
                for (int u = 0; u < 4; ++u) sB[r * 32 + c + u] = (gn < N && k0 + c + u < K) ? half(float(qw[(size_t)gn * K + k0 + c + u])) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 4; ++kk) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sgm * 16 + 0) * 32 + kk * 8, 32);
            simdgroup_load(a1, sA + (sgm * 16 + 8) * 32 + kk * 8, 32);
            simdgroup_load(b0, sB + (sgn * 16 + 0) * 32 + kk * 8, 32, ulong2(0, 0), true);
            simdgroup_load(b1, sB + (sgn * 16 + 8) * 32 + kk * 8, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    for (int i = 0; i < 2; ++i) {
        const int gm = m0 + sgm * 16 + i * 8 + int(fm);
        if (gm < M) {
            for (int j = 0; j < 2; ++j) {
                const int gn = n0 + sgn * 16 + j * 8 + int(fn);
                if (gn < N) Y[(size_t)gm * N + gn] = acc[i][j].thread_elements()[0] * scales[gn];
                if (gn + 1 < N) Y[(size_t)gm * N + gn + 1] = acc[i][j].thread_elements()[1] * scales[gn + 1];
            }
        }
    }
}

// --- F32 simdgroup_matrix 8x8 GEMM for M > 8 (prefill controllers, sinks, dynamic sconv projs!)
kernel void ink_linear_f32_mm(
    device const float* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant int& N       [[buffer(3)]],
    constant int& K       [[buffer(4)]],
    constant int& M       [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half sA[32 * 32];
    threadgroup half sB[64 * 32];
    const int m0 = int(tgp.y) * 32, n0 = int(tgp.x) * 64;
    if (m0 >= M || n0 >= N) return;
    const int sgm = int(sg >> 2), sgn = int(sg & 3u);
    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int k0 = 0; k0 < K; k0 += 32) {
        for (uint idx = tid * 4; idx < 32 * 32; idx += 256 * 4) {
            const int r = int(idx >> 5), c = int(idx & 31u), gm = m0 + r;
            if (gm < M && k0 + c + 3 < K)
                *((threadgroup half4*)(sA + r * 32 + c)) = half4(*((device const float4*)(X + (size_t)gm * K + k0 + c)));
            else
                for (int u = 0; u < 4; ++u) sA[r * 32 + c + u] = (gm < M && k0 + c + u < K) ? half(X[(size_t)gm * K + k0 + c + u]) : half(0.0h);
        }
        for (uint idx = tid * 4; idx < 64 * 32; idx += 256 * 4) {
            const int r = int(idx >> 5), c = int(idx & 31u), gn = n0 + r;
            if (gn < N && k0 + c + 3 < K)
                *((threadgroup half4*)(sB + r * 32 + c)) = half4(*((device const float4*)(W + (size_t)gn * K + k0 + c)));
            else
                for (int u = 0; u < 4; ++u) sB[r * 32 + c + u] = (gn < N && k0 + c + u < K) ? half(W[(size_t)gn * K + k0 + c + u]) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 4; ++kk) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sgm * 16 + 0) * 32 + kk * 8, 32);
            simdgroup_load(a1, sA + (sgm * 16 + 8) * 32 + kk * 8, 32);
            simdgroup_load(b0, sB + (sgn * 16 + 0) * 32 + kk * 8, 32, ulong2(0, 0), true);
            simdgroup_load(b1, sB + (sgn * 16 + 8) * 32 + kk * 8, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    for (int i = 0; i < 2; ++i) {
        const int gm = m0 + sgm * 16 + i * 8 + int(fm);
        if (gm < M) {
            for (int j = 0; j < 2; ++j) {
                const int gn = n0 + sgn * 16 + j * 8 + int(fn);
                if (gn < N) Y[(size_t)gm * N + gn] = acc[i][j].thread_elements()[0];
                if (gn + 1 < N) Y[(size_t)gm * N + gn + 1] = acc[i][j].thread_elements()[1];
            }
        }
    }
}

// --- F32 Linear (exact FP32! 2D grid ((N+3)/4, (M+3)/4) for M=1..127 -> saturates all 40 cores!)
kernel void ink_linear_f32(
    device const float* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant int& N       [[buffer(3)]],
    constant int& K       [[buffer(4)]],
    constant int& M       [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5, lane = tid & 31;
    const int row = int(tgp.x) * 4 + int(sg);
    if (row >= N) return;
    const int m0 = int(tgp.y) * 4;
    if (m0 >= M) return;
    device const float* wp = W + (size_t)row * K;
    const int K4 = K >> 2;
    if (M == 1) {
        float acc = 0.0f;
        device const float4* w4 = (device const float4*)wp;
        device const float4* x4 = (device const float4*)X;
        for (int k = int(lane); k < K4; k += 32) acc += dot(w4[k], x4[k]);
        const float v = simd_sum(acc);
        if (lane == 0) Y[row] = v;
        return;
    }
    const int mm = min(4, M - m0);
    float a[4] = {0, 0, 0, 0};
    for (int k = int(lane); k < K4; k += 32) {
        const float4 wv = ((device const float4*)wp)[k];
        for (int i = 0; i < mm; ++i) a[i] += dot(wv, ((device const float4*)(X + (size_t)(m0 + i) * K))[k]);
    }
    for (int i = 0; i < mm; ++i) {
        const float v = simd_sum(a[i]);
        if (lane == 0) Y[(size_t)(m0 + i) * N + row] = v;
    }
}

// --- Exact FP32 simdgroup_float8x8 Tiled GEMM (BM=32, BN=32, BK=16, 4 SGs = 128 threads, ZERO FP16 truncation!)
// Used for MoE router at M >= 64 -> ~70x faster than serial ink_linear_f32 with exact FP32 routing!
kernel void ink_linear_f32_exact_mm(
    device const float* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant int& N       [[buffer(3)]],
    constant int& K       [[buffer(4)]],
    constant int& M       [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sA[32 * 16];
    threadgroup float sB[32 * 16];
    threadgroup float sO[32 * 32];
    const int m0 = int(tgp.y) * 32;
    const int n0 = int(tgp.x) * 32;
    if (m0 >= M || n0 >= N) return;

    const int sgm = int(sg >> 1);  // 0..1 -> 16 rows/SG
    const int sgn = int(sg & 1u);  // 0..1 -> 16 cols/SG
    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int r = int(tid >> 2);         // 0..31
    const int c4 = int((tid & 3u) * 4u); // 0, 4, 8, 12
    const int gm = m0 + r;
    const int gn = n0 + r;
    for (int k0 = 0; k0 < K; k0 += 16) {
        if (gm < M && k0 + c4 + 3 < K) {
            *((threadgroup float4*)(sA + r * 16 + c4)) = *((device const float4*)(X + (size_t)gm * K + k0 + c4));
        } else {
            for (int u = 0; u < 4; ++u)
                sA[r * 16 + c4 + u] = (gm < M && k0 + c4 + u < K) ? X[(size_t)gm * K + k0 + c4 + u] : 0.0f;
        }
        if (gn < N && k0 + c4 + 3 < K) {
            *((threadgroup float4*)(sB + r * 16 + c4)) = *((device const float4*)(W + (size_t)gn * K + k0 + c4));
        } else {
            for (int u = 0; u < 4; ++u)
                sB[r * 16 + c4 + u] = (gn < N && k0 + c4 + u < K) ? W[(size_t)gn * K + k0 + c4 + u] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 2; ++kk) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sgm * 16 + 0) * 16 + kk * 8, 16);
            simdgroup_load(a1, sA + (sgm * 16 + 8) * 16 + kk * 8, 16);
            simdgroup_load(b0, sB + (sgn * 16 + 0) * 16 + kk * 8, 16, ulong2(0, 0), true);
            simdgroup_load(b1, sB + (sgn * 16 + 8) * 16 + kk * 8, 16, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            simdgroup_store(acc[i][j], sO + (sgm * 16 + i * 8) * 32 + (sgn * 16 + j * 8), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < 32 * 32; idx += 128) {
        const int om = idx >> 5, on = idx & 31;
        if (m0 + om < M && n0 + on < N) {
            Y[(size_t)(m0 + om) * N + (n0 + on)] = sO[idx];
        }
    }
}

// ============================================================================
// BF16W exact-order linear kernels (FMT_BF16X)
//
// These replicate ink_linear_f32 / ink_linear_f32_mm / ink_linear_f32_exact_mm
// instruction-for-instruction; the ONLY difference is that weights are loaded as
// packed BF16 ushort4 and widened to float with bf16x4_to_f32() before use.
// bf16 -> f32 widening is EXACT (bit-shift, no rounding), so for weights whose F32
// storage is itself the widening of BF16 values (SQ10 controllers + router), every
// FMA sees the identical f32 inputs in the identical lane assignment and reduction
// order -> the outputs are bit-identical to the F32 kernels by construction.
// Do NOT use the tuned ink_linear_bf16_mv1/mm8/mm family for FMT_BF16X tensors:
// those reorder the accumulation (2x-float4 interleave, fp16 staging tiles) and
// would break bit-identity against the F32 reference.
// ============================================================================

// --- BF16W Linear (exact FP32 GEMV, clone of ink_linear_f32 with bf16 weight widening!)
kernel void ink_linear_bf16w(
    device const ushort* W [[buffer(0)]],
    device const float* X  [[buffer(1)]],
    device float* Y        [[buffer(2)]],
    constant int& N        [[buffer(3)]],
    constant int& K        [[buffer(4)]],
    constant int& M        [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5, lane = tid & 31;
    const int row = int(tgp.x) * 4 + int(sg);
    if (row >= N) return;
    const int m0 = int(tgp.y) * 4;
    if (m0 >= M) return;
    device const ushort* wp = W + (size_t)row * K;
    const int K4 = K >> 2;
    if (M == 1) {
        float acc = 0.0f;
        device const ushort4* w4 = (device const ushort4*)wp;
        device const float4* x4 = (device const float4*)X;
        for (int k = int(lane); k < K4; k += 32) acc += dot(bf16x4_to_f32(w4[k]), x4[k]);
        const float v = simd_sum(acc);
        if (lane == 0) Y[row] = v;
        return;
    }
    const int mm = min(4, M - m0);
    float a[4] = {0, 0, 0, 0};
    for (int k = int(lane); k < K4; k += 32) {
        const float4 wv = bf16x4_to_f32(((device const ushort4*)wp)[k]);
        for (int i = 0; i < mm; ++i) a[i] += dot(wv, ((device const float4*)(X + (size_t)(m0 + i) * K))[k]);
    }
    for (int i = 0; i < mm; ++i) {
        const float v = simd_sum(a[i]);
        if (lane == 0) Y[(size_t)(m0 + i) * N + row] = v;
    }
}

// --- BF16W Tiled GEMM for M > 8 (clone of ink_linear_f32_mm; fp16 staging of widened bf16
// is the identical value stream as fp16 staging of the widened-f32 originals!)
kernel void ink_linear_bf16w_mm(
    device const ushort* W [[buffer(0)]],
    device const float* X  [[buffer(1)]],
    device float* Y        [[buffer(2)]],
    constant int& N        [[buffer(3)]],
    constant int& K        [[buffer(4)]],
    constant int& M        [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half sA[32 * 32];
    threadgroup half sB[64 * 32];
    const int m0 = int(tgp.y) * 32, n0 = int(tgp.x) * 64;
    if (m0 >= M || n0 >= N) return;
    const int sgm = int(sg >> 2), sgn = int(sg & 3u);
    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int k0 = 0; k0 < K; k0 += 32) {
        for (uint idx = tid * 4; idx < 32 * 32; idx += 256 * 4) {
            const int r = int(idx >> 5), c = int(idx & 31u), gm = m0 + r;
            if (gm < M && k0 + c + 3 < K)
                *((threadgroup half4*)(sA + r * 32 + c)) = half4(*((device const float4*)(X + (size_t)gm * K + k0 + c)));
            else
                for (int u = 0; u < 4; ++u) sA[r * 32 + c + u] = (gm < M && k0 + c + u < K) ? half(X[(size_t)gm * K + k0 + c + u]) : half(0.0h);
        }
        for (uint idx = tid * 4; idx < 64 * 32; idx += 256 * 4) {
            const int r = int(idx >> 5), c = int(idx & 31u), gn = n0 + r;
            if (gn < N && k0 + c + 3 < K)
                *((threadgroup half4*)(sB + r * 32 + c)) = half4(bf16x4_to_f32(*((device const ushort4*)(W + (size_t)gn * K + k0 + c))));
            else
                for (int u = 0; u < 4; ++u) sB[r * 32 + c + u] = (gn < N && k0 + c + u < K) ? half(bf16_to_f32(W[(size_t)gn * K + k0 + c + u])) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 4; ++kk) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sgm * 16 + 0) * 32 + kk * 8, 32);
            simdgroup_load(a1, sA + (sgm * 16 + 8) * 32 + kk * 8, 32);
            simdgroup_load(b0, sB + (sgn * 16 + 0) * 32 + kk * 8, 32, ulong2(0, 0), true);
            simdgroup_load(b1, sB + (sgn * 16 + 8) * 32 + kk * 8, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    for (int i = 0; i < 2; ++i) {
        const int gm = m0 + sgm * 16 + i * 8 + int(fm);
        if (gm < M) {
            for (int j = 0; j < 2; ++j) {
                const int gn = n0 + sgn * 16 + j * 8 + int(fn);
                if (gn < N) Y[(size_t)gm * N + gn] = acc[i][j].thread_elements()[0];
                if (gn + 1 < N) Y[(size_t)gm * N + gn + 1] = acc[i][j].thread_elements()[1];
            }
        }
    }
}

// --- Exact FP32 simdgroup_float8x8 Tiled GEMM with BF16W weights (clone of ink_linear_f32_exact_mm!)
// Used for the MoE router at M >= 64: keeps the exact-FP32 routing contract while halving
// the router weight stream.
kernel void ink_linear_bf16w_exact_mm(
    device const ushort* W [[buffer(0)]],
    device const float* X  [[buffer(1)]],
    device float* Y        [[buffer(2)]],
    constant int& N        [[buffer(3)]],
    constant int& K        [[buffer(4)]],
    constant int& M        [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sA[32 * 16];
    threadgroup float sB[32 * 16];
    threadgroup float sO[32 * 32];
    const int m0 = int(tgp.y) * 32;
    const int n0 = int(tgp.x) * 32;
    if (m0 >= M || n0 >= N) return;

    const int sgm = int(sg >> 1);  // 0..1 -> 16 rows/SG
    const int sgn = int(sg & 1u);  // 0..1 -> 16 cols/SG
    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int r = int(tid >> 2);         // 0..31
    const int c4 = int((tid & 3u) * 4u); // 0, 4, 8, 12
    const int gm = m0 + r;
    const int gn = n0 + r;
    for (int k0 = 0; k0 < K; k0 += 16) {
        if (gm < M && k0 + c4 + 3 < K) {
            *((threadgroup float4*)(sA + r * 16 + c4)) = *((device const float4*)(X + (size_t)gm * K + k0 + c4));
        } else {
            for (int u = 0; u < 4; ++u)
                sA[r * 16 + c4 + u] = (gm < M && k0 + c4 + u < K) ? X[(size_t)gm * K + k0 + c4 + u] : 0.0f;
        }
        if (gn < N && k0 + c4 + 3 < K) {
            *((threadgroup float4*)(sB + r * 16 + c4)) = bf16x4_to_f32(*((device const ushort4*)(W + (size_t)gn * K + k0 + c4)));
        } else {
            for (int u = 0; u < 4; ++u)
                sB[r * 16 + c4 + u] = (gn < N && k0 + c4 + u < K) ? bf16_to_f32(W[(size_t)gn * K + k0 + c4 + u]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 2; ++kk) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sgm * 16 + 0) * 16 + kk * 8, 16);
            simdgroup_load(a1, sA + (sgm * 16 + 8) * 16 + kk * 8, 16);
            simdgroup_load(b0, sB + (sgn * 16 + 0) * 16 + kk * 8, 16, ulong2(0, 0), true);
            simdgroup_load(b1, sB + (sgn * 16 + 8) * 16 + kk * 8, 16, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            simdgroup_store(acc[i][j], sO + (sgm * 16 + i * 8) * 32 + (sgn * 16 + j * 8), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < 32 * 32; idx += 128) {
        const int om = idx >> 5, on = idx & 31;
        if (m0 + om < M && n0 + on < N) {
            Y[(size_t)(m0 + om) * N + (n0 + on)] = sO[idx];
        }
    }
}

// --- FAST 2-Row-per-SG Register-Only S_K Linear (16 rows/TG! Huge speedup on S6_K unembed & S5_K DSpark!)
template <int F>
kernel void ink_linear_sk_mv(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant int& N       [[buffer(3)]],
    constant int& K       [[buffer(4)]],
    constant int& M       [[buffer(5)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5, lane = tid & 31;
    const int row0 = int(tg) * 16 + int(sg) * 2;
    if (row0 >= N) return;
    const bool has1 = (row0 + 1) < N;
    constexpr int SB = sk_sb_bytes(F);
    const int nsb = K >> 8;
    const size_t rowb = (size_t)nsb * SB;
    device const uchar* r0 = W + (size_t)row0 * rowb;
    device const uchar* r1 = has1 ? (r0 + rowb) : r0;

    if (M == 1) {
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int unit = int(lane); unit < nsb * 32; unit += 32) {
            const int sbi = unit >> 5, u = unit & 31, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
            device const float4* xp = (device const float4*)(X + sbi * 256 + j);
            const float4 x0 = xp[0], x1 = xp[1];
            {
                device const uchar* blk = r0 + (size_t)sbi * SB;
                const float eff = float(as_type<half>(ld16(blk))) * (float(blk[2 + g]) * (1.0f / 255.0f));
                float4 w0, w1;
                sk_w8<F>(blk + 6, j, w0, w1);
                acc0 = fma(eff, dot(w0, x0) + dot(w1, x1), acc0);
            }
            if (has1) {
                device const uchar* blk = r1 + (size_t)sbi * SB;
                const float eff = float(as_type<half>(ld16(blk))) * (float(blk[2 + g]) * (1.0f / 255.0f));
                float4 w0, w1;
                sk_w8<F>(blk + 6, j, w0, w1);
                acc1 = fma(eff, dot(w0, x0) + dot(w1, x1), acc1);
            }
        }
        const float v0 = simd_sum(acc0);
        if (lane == 0) Y[row0] = v0;
        if (has1) {
            const float v1 = simd_sum(acc1);
            if (lane == 0) Y[row0 + 1] = v1;
        }
        return;
    }

    if (M <= 8) {
        float a0[8] = {0, 0, 0, 0, 0, 0, 0, 0}, a1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int unit = int(lane); unit < nsb * 32; unit += 32) {
            const int sbi = unit >> 5, u = unit & 31, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
            device const uchar* b0 = r0 + (size_t)sbi * SB;
            const float e0 = float(as_type<half>(ld16(b0))) * (float(b0[2 + g]) * (1.0f / 255.0f));
            float4 w00, w01;
            sk_w8<F>(b0 + 6, j, w00, w01);
            float e1 = 0.0f; float4 w10 = 0.0f, w11 = 0.0f;
            if (has1) {
                device const uchar* b1 = r1 + (size_t)sbi * SB;
                e1 = float(as_type<half>(ld16(b1))) * (float(b1[2 + g]) * (1.0f / 255.0f));
                sk_w8<F>(b1 + 6, j, w10, w11);
            }
            for (int i = 0; i < M; ++i) {
                device const float4* xp = (device const float4*)(X + (size_t)i * K + sbi * 256 + j);
                const float4 x0 = xp[0], x1 = xp[1];
                a0[i] = fma(e0, dot(w00, x0) + dot(w01, x1), a0[i]);
                if (has1) a1[i] = fma(e1, dot(w10, x0) + dot(w11, x1), a1[i]);
            }
        }
        for (int i = 0; i < M; ++i) {
            const float v0 = simd_sum(a0[i]);
            if (lane == 0) Y[(size_t)i * N + row0] = v0;
            if (has1) {
                const float v1 = simd_sum(a1[i]);
                if (lane == 0) Y[(size_t)i * N + row0 + 1] = v1;
            }
        }
        return;
    }

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mm = min(4, M - m0);
        float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0};
        for (int unit = int(lane); unit < nsb * 32; unit += 32) {
            const int sbi = unit >> 5, u = unit & 31, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
            device const uchar* b0 = r0 + (size_t)sbi * SB;
            const float e0 = float(as_type<half>(ld16(b0))) * (float(b0[2 + g]) * (1.0f / 255.0f));
            float4 w00, w01;
            sk_w8<F>(b0 + 6, j, w00, w01);
            float e1 = 0.0f; float4 w10 = 0.0f, w11 = 0.0f;
            if (has1) {
                device const uchar* b1 = r1 + (size_t)sbi * SB;
                e1 = float(as_type<half>(ld16(b1))) * (float(b1[2 + g]) * (1.0f / 255.0f));
                sk_w8<F>(b1 + 6, j, w10, w11);
            }
            for (int i = 0; i < mm; ++i) {
                device const float4* xp = (device const float4*)(X + (size_t)(m0 + i) * K + sbi * 256 + j);
                const float4 x0 = xp[0], x1 = xp[1];
                a0[i] = fma(e0, dot(w00, x0) + dot(w01, x1), a0[i]);
                if (has1) a1[i] = fma(e1, dot(w10, x0) + dot(w11, x1), a1[i]);
            }
        }
        for (int i = 0; i < mm; ++i) {
            const float v0 = simd_sum(a0[i]);
            if (lane == 0) Y[(size_t)(m0 + i) * N + row0] = v0;
            if (has1) {
                const float v1 = simd_sum(a1[i]);
                if (lane == 0) Y[(size_t)(m0 + i) * N + row0 + 1] = v1;
            }
        }
    }
}

#define INK_LINSK(F) template [[host_name("ink_linear_sk_mv_" #F)]] kernel void ink_linear_sk_mv<F>(device const uchar*, device const float*, device float*, constant int&, constant int&, constant int&, uint, uint);
INK_LINSK(2) INK_LINSK(3) INK_LINSK(4) INK_LINSK(5) INK_LINSK(6) INK_LINSK(8)

// --- S6_K simdgroup_matrix 8x64 GEMM for M=2..8 (single DRAM pass on SQ-15/SQ-10 DSpark M=8 verify unembed!)
kernel void ink_linear_sk6_mm8(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant int& N       [[buffer(3)]],
    constant int& K       [[buffer(4)]],
    constant int& M       [[buffer(5)]],
    constant int& row0    [[buffer(6)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half sA[8 * 32];
    threadgroup half sB[64 * 32];
    const int n0 = int(tg) * 64;
    if (n0 >= N) return;
    constexpr int SB = 198;
    const size_t rowb = (size_t)(K >> 8) * SB;
    const int br = int(tid >> 2), bc = int((tid & 3u) * 8u);
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int k0 = 0; k0 < K; k0 += 32) {
        const int ar = int(tid >> 5), ac = int(tid & 31u);
        sA[tid] = (ar < M && k0 + ac < K) ? half(X[(size_t)ar * K + k0 + ac]) : half(0.0h);
        const int gn = n0 + br;
        if (gn < N) {
            const int col = k0 + bc;
            const int sbi = col >> 8, j = col & 255, g = j >> 6;
            device const uchar* blk = W + (size_t)gn * rowb + (size_t)sbi * SB;
            const float eff = float(as_type<half>(ld16(blk))) * (float(blk[2 + g]) * (1.0f / 255.0f));
            float4 w0, w1;
            sk_w8<6>(blk + 6, j, w0, w1);
            *((threadgroup half4*)(sB + br * 32 + bc + 0)) = half4(w0 * eff);
            *((threadgroup half4*)(sB + br * 32 + bc + 4)) = half4(w1 * eff);
        } else {
            *((threadgroup half4*)(sB + br * 32 + bc + 0)) = half4(0.0h);
            *((threadgroup half4*)(sB + br * 32 + bc + 4)) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 4; ++kk) {
            simdgroup_half8x8 a0, b0;
            simdgroup_load(a0, sA + kk * 8, 32);
            simdgroup_load(b0, sB + (int(sg) * 8) * 32 + kk * 8, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a0, b0, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint qid = lane >> 2;
    const int gm = int((qid & 4u) + ((lane >> 1) & 3u));
    const int gn = n0 + int(sg) * 8 + int((qid & 2u) * 2u + (lane & 1u) * 2u);
    if (gm < M) {
        if (gn < N) Y[(size_t)gm * N + gn] = acc.thread_elements()[0];
        if (gn + 1 < N) Y[(size_t)gm * N + gn + 1] = acc.thread_elements()[1];
    }
}

// --- S5_K simdgroup_matrix 8x64 GEMM for M=2..8 (3.1x less DRAM than FP16 for SQ-10/SQ-15 DSpark layers!)
kernel void ink_linear_sk5_mm8(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant int& N       [[buffer(3)]],
    constant int& K       [[buffer(4)]],
    constant int& M       [[buffer(5)]],
    constant int& row0    [[buffer(6)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half sA[8 * 32];
    threadgroup half sB[64 * 32];
    const int n0 = int(tg) * 64;
    if (n0 >= N) return;
    constexpr int SB = 166;
    const size_t rowb = (size_t)(K >> 8) * SB;
    const int br = int(tid >> 2), bc = int((tid & 3u) * 8u);
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int k0 = 0; k0 < K; k0 += 32) {
        const int ar = int(tid >> 5), ac = int(tid & 31u);
        sA[tid] = (ar < M && k0 + ac < K) ? half(X[(size_t)ar * K + k0 + ac]) : half(0.0h);
        const int gn = n0 + br;
        if (gn < N) {
            const int col = k0 + bc;
            const int sbi = col >> 8, j = col & 255, g = j >> 6;
            device const uchar* blk = W + (size_t)gn * rowb + (size_t)sbi * SB;
            const float eff = float(as_type<half>(ld16(blk))) * (float(blk[2 + g]) * (1.0f / 255.0f));
            float4 w0, w1;
            sk_w8<5>(blk + 6, j, w0, w1);
            *((threadgroup half4*)(sB + br * 32 + bc + 0)) = half4(w0 * eff);
            *((threadgroup half4*)(sB + br * 32 + bc + 4)) = half4(w1 * eff);
        } else {
            *((threadgroup half4*)(sB + br * 32 + bc + 0)) = half4(0.0h);
            *((threadgroup half4*)(sB + br * 32 + bc + 4)) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 4; ++kk) {
            simdgroup_half8x8 a0, b0;
            simdgroup_load(a0, sA + kk * 8, 32);
            simdgroup_load(b0, sB + (int(sg) * 8) * 32 + kk * 8, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a0, b0, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint qid = lane >> 2;
    const int gm = int((qid & 4u) + ((lane >> 1) & 3u));
    const int gn = n0 + int(sg) * 8 + int((qid & 2u) * 2u + (lane & 1u) * 2u);
    if (gm < M) {
        if (gn < N) Y[(size_t)gm * N + gn] = acc.thread_elements()[0];
        if (gn + 1 < N) Y[(size_t)gm * N + gn + 1] = acc.thread_elements()[1];
    }
}

// --- SF4 (NVFP4: E2M1 codes + F8_E4M3 scale/16w + F32 outer) dense linear GEMVs ---
// Dense tensor body layout (matches sk_codecs.hpp dot_sf4_f32_row and the MoE expert layout):
//   [4x F32 header: amax, denom, 0, 0] outer = hdr[0] / hdr[1]
//   [N rows x K/2 bytes packed E2M1 nibbles (low = even col, high = odd col)]
//   [N rows x K/16 bytes F8_E4M3FN block scales (1 per 16 weights)]
// Requires K % 16 == 0. Per-lane unit = one 16-weight block: 8B codes (uint2) + 1B scale.

// M=1: 32 rows per threadgroup (4 rows per simdgroup), one block per lane per iter.
kernel void ink_linear_sf4_mv1(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant int& N       [[buffer(3)]],
    constant int& K       [[buffer(4)]],
    constant int& M       [[buffer(5)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    (void)M;
    const uint sg = tid >> 5, lane = tid & 31;
    const int row0 = int(tg) * 32 + int(sg) * 4;
    if (row0 >= N) return;
    const bool h1 = (row0 + 1) < N, h2 = (row0 + 2) < N, h3 = (row0 + 3) < N;
    device const float* hdr = (device const float*)W;
    const float outer = hdr[0] / hdr[1];
    const int Kc = K >> 1, Ks = K >> 4;
    device const uchar* p_base = W + 16;
    device const uchar* s_base = p_base + (size_t)N * Kc;
    device const uint2* q0p = (device const uint2*)(p_base + (size_t)row0 * Kc);
    device const uint2* q1p = (device const uint2*)(p_base + (size_t)(row0 + (h1 ? 1 : 0)) * Kc);
    device const uint2* q2p = (device const uint2*)(p_base + (size_t)(row0 + (h2 ? 2 : 0)) * Kc);
    device const uint2* q3p = (device const uint2*)(p_base + (size_t)(row0 + (h3 ? 3 : 0)) * Kc);
    device const uchar* s0p = s_base + (size_t)row0 * Ks;
    device const uchar* s1p = s_base + (size_t)(row0 + (h1 ? 1 : 0)) * Ks;
    device const uchar* s2p = s_base + (size_t)(row0 + (h2 ? 2 : 0)) * Ks;
    device const uchar* s3p = s_base + (size_t)(row0 + (h3 ? 3 : 0)) * Ks;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int b = int(lane); b < Ks; b += 32) {
        device const float4* xp = (device const float4*)(X + b * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        {
            const uint2 bg = q0p[b];
            const float4 wg0 = float4(kE2M1[bg.x & 15u], kE2M1[(bg.x >> 4) & 15u], kE2M1[(bg.x >> 8) & 15u], kE2M1[(bg.x >> 12) & 15u]);
            const float4 wg1 = float4(kE2M1[(bg.x >> 16) & 15u], kE2M1[(bg.x >> 20) & 15u], kE2M1[(bg.x >> 24) & 15u], kE2M1[bg.x >> 28]);
            const float4 wg2 = float4(kE2M1[bg.y & 15u], kE2M1[(bg.y >> 4) & 15u], kE2M1[(bg.y >> 8) & 15u], kE2M1[(bg.y >> 12) & 15u]);
            const float4 wg3 = float4(kE2M1[(bg.y >> 16) & 15u], kE2M1[(bg.y >> 20) & 15u], kE2M1[(bg.y >> 24) & 15u], kE2M1[bg.y >> 28]);
            a0 = fma(e4m3_to_f32(s0p[b]) * outer, dot(wg0, x0) + dot(wg1, x1) + dot(wg2, x2) + dot(wg3, x3), a0);
        }
        if (h1) {
            const uint2 bg = q1p[b];
            const float4 wg0 = float4(kE2M1[bg.x & 15u], kE2M1[(bg.x >> 4) & 15u], kE2M1[(bg.x >> 8) & 15u], kE2M1[(bg.x >> 12) & 15u]);
            const float4 wg1 = float4(kE2M1[(bg.x >> 16) & 15u], kE2M1[(bg.x >> 20) & 15u], kE2M1[(bg.x >> 24) & 15u], kE2M1[bg.x >> 28]);
            const float4 wg2 = float4(kE2M1[bg.y & 15u], kE2M1[(bg.y >> 4) & 15u], kE2M1[(bg.y >> 8) & 15u], kE2M1[(bg.y >> 12) & 15u]);
            const float4 wg3 = float4(kE2M1[(bg.y >> 16) & 15u], kE2M1[(bg.y >> 20) & 15u], kE2M1[(bg.y >> 24) & 15u], kE2M1[bg.y >> 28]);
            a1 = fma(e4m3_to_f32(s1p[b]) * outer, dot(wg0, x0) + dot(wg1, x1) + dot(wg2, x2) + dot(wg3, x3), a1);
        }
        if (h2) {
            const uint2 bg = q2p[b];
            const float4 wg0 = float4(kE2M1[bg.x & 15u], kE2M1[(bg.x >> 4) & 15u], kE2M1[(bg.x >> 8) & 15u], kE2M1[(bg.x >> 12) & 15u]);
            const float4 wg1 = float4(kE2M1[(bg.x >> 16) & 15u], kE2M1[(bg.x >> 20) & 15u], kE2M1[(bg.x >> 24) & 15u], kE2M1[bg.x >> 28]);
            const float4 wg2 = float4(kE2M1[bg.y & 15u], kE2M1[(bg.y >> 4) & 15u], kE2M1[(bg.y >> 8) & 15u], kE2M1[(bg.y >> 12) & 15u]);
            const float4 wg3 = float4(kE2M1[(bg.y >> 16) & 15u], kE2M1[(bg.y >> 20) & 15u], kE2M1[(bg.y >> 24) & 15u], kE2M1[bg.y >> 28]);
            a2 = fma(e4m3_to_f32(s2p[b]) * outer, dot(wg0, x0) + dot(wg1, x1) + dot(wg2, x2) + dot(wg3, x3), a2);
        }
        if (h3) {
            const uint2 bg = q3p[b];
            const float4 wg0 = float4(kE2M1[bg.x & 15u], kE2M1[(bg.x >> 4) & 15u], kE2M1[(bg.x >> 8) & 15u], kE2M1[(bg.x >> 12) & 15u]);
            const float4 wg1 = float4(kE2M1[(bg.x >> 16) & 15u], kE2M1[(bg.x >> 20) & 15u], kE2M1[(bg.x >> 24) & 15u], kE2M1[bg.x >> 28]);
            const float4 wg2 = float4(kE2M1[bg.y & 15u], kE2M1[(bg.y >> 4) & 15u], kE2M1[(bg.y >> 8) & 15u], kE2M1[(bg.y >> 12) & 15u]);
            const float4 wg3 = float4(kE2M1[(bg.y >> 16) & 15u], kE2M1[(bg.y >> 20) & 15u], kE2M1[(bg.y >> 24) & 15u], kE2M1[bg.y >> 28]);
            a3 = fma(e4m3_to_f32(s3p[b]) * outer, dot(wg0, x0) + dot(wg1, x1) + dot(wg2, x2) + dot(wg3, x3), a3);
        }
    }
    const float v0 = simd_sum(a0);
    const float v1 = simd_sum(a1);
    const float v2 = simd_sum(a2);
    const float v3 = simd_sum(a3);
    if (lane == 0) {
        Y[row0] = v0;
        if (h1) Y[row0 + 1] = v1;
        if (h2) Y[row0 + 2] = v2;
        if (h3) Y[row0 + 3] = v3;
    }
}

// M>=2 (register GEMV, M<=8 fast path + M>8 chunks of 4): 16 rows/TG (2 rows per simdgroup).
// Decode helper: one 16-weight block -> 4 float4s.
static inline void sf4_block16(uint2 bg, thread float4& w0, thread float4& w1, thread float4& w2, thread float4& w3) {
    w0 = float4(kE2M1[bg.x & 15u], kE2M1[(bg.x >> 4) & 15u], kE2M1[(bg.x >> 8) & 15u], kE2M1[(bg.x >> 12) & 15u]);
    w1 = float4(kE2M1[(bg.x >> 16) & 15u], kE2M1[(bg.x >> 20) & 15u], kE2M1[(bg.x >> 24) & 15u], kE2M1[bg.x >> 28]);
    w2 = float4(kE2M1[bg.y & 15u], kE2M1[(bg.y >> 4) & 15u], kE2M1[(bg.y >> 8) & 15u], kE2M1[(bg.y >> 12) & 15u]);
    w3 = float4(kE2M1[(bg.y >> 16) & 15u], kE2M1[(bg.y >> 20) & 15u], kE2M1[(bg.y >> 24) & 15u], kE2M1[bg.y >> 28]);
}

kernel void ink_linear_sf4_mv(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant int& N       [[buffer(3)]],
    constant int& K       [[buffer(4)]],
    constant int& M       [[buffer(5)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5, lane = tid & 31;
    const int row0 = int(tg) * 16 + int(sg) * 2;
    if (row0 >= N) return;
    const bool has1 = (row0 + 1) < N;
    device const float* hdr = (device const float*)W;
    const float outer = hdr[0] / hdr[1];
    const int Kc = K >> 1, Ks = K >> 4;
    device const uchar* p_base = W + 16;
    device const uchar* s_base = p_base + (size_t)N * Kc;
    device const uint2* q0p = (device const uint2*)(p_base + (size_t)row0 * Kc);
    device const uint2* q1p = (device const uint2*)(p_base + (size_t)(row0 + (has1 ? 1 : 0)) * Kc);
    device const uchar* s0p = s_base + (size_t)row0 * Ks;
    device const uchar* s1p = s_base + (size_t)(row0 + (has1 ? 1 : 0)) * Ks;

    if (M <= 8) {
        float a0[8] = {0,0,0,0,0,0,0,0}, a1[8] = {0,0,0,0,0,0,0,0};
        for (int b = int(lane); b < Ks; b += 32) {
            float4 w00, w01, w02, w03, w10, w11, w12, w13;
            sf4_block16(q0p[b], w00, w01, w02, w03);
            const float sc0 = e4m3_to_f32(s0p[b]) * outer;
            float sc1 = 0.0f;
            if (has1) { sf4_block16(q1p[b], w10, w11, w12, w13); sc1 = e4m3_to_f32(s1p[b]) * outer; }
            #pragma unroll 8
            for (int i = 0; i < M; ++i) {
                device const float4* xp = (device const float4*)(X + (size_t)i * K + b * 16);
                const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                a0[i] = fma(sc0, dot(w00, x0) + dot(w01, x1) + dot(w02, x2) + dot(w03, x3), a0[i]);
                if (has1) a1[i] = fma(sc1, dot(w10, x0) + dot(w11, x1) + dot(w12, x2) + dot(w13, x3), a1[i]);
            }
        }
        for (int i = 0; i < M; ++i) {
            const float v0 = simd_sum(a0[i]);
            const float v1 = simd_sum(a1[i]);
            if (lane == 0) {
                Y[(size_t)i * N + row0] = v0;
                if (has1) Y[(size_t)i * N + row0 + 1] = v1;
            }
        }
        return;
    }

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mm = min(4, M - m0);
        float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0};
        for (int b = int(lane); b < Ks; b += 32) {
            float4 w00, w01, w02, w03, w10, w11, w12, w13;
            sf4_block16(q0p[b], w00, w01, w02, w03);
            const float sc0 = e4m3_to_f32(s0p[b]) * outer;
            float sc1 = 0.0f;
            if (has1) { sf4_block16(q1p[b], w10, w11, w12, w13); sc1 = e4m3_to_f32(s1p[b]) * outer; }
            for (int i = 0; i < mm; ++i) {
                device const float4* xp = (device const float4*)(X + (size_t)(m0 + i) * K + b * 16);
                const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                a0[i] = fma(sc0, dot(w00, x0) + dot(w01, x1) + dot(w02, x2) + dot(w03, x3), a0[i]);
                if (has1) a1[i] = fma(sc1, dot(w10, x0) + dot(w11, x1) + dot(w12, x2) + dot(w13, x3), a1[i]);
            }
        }
        for (int i = 0; i < mm; ++i) {
            const float v0 = simd_sum(a0[i]);
            const float v1 = simd_sum(a1[i]);
            if (lane == 0) {
                Y[(size_t)(m0 + i) * N + row0] = v0;
                if (has1) Y[(size_t)(m0 + i) * N + row0 + 1] = v1;
            }
        }
    }
}

// ============================================================================
// 4. Inkling-2-Mini MoE Pipeline (Register-Only Decoders + 8-Token Micro-Batching!)
// ============================================================================

// --- SF4 threadgroup-SRAM fp4-pair LUT variants (env-gated INK_SF4_TGLUT=1) ---
// The stock sf4 kernels above decode each nibble through constant float kE2M1[16]
// with per-lane divergent indices. These variants instead stage one 256-entry
// half2 pair LUT (1 KiB) in threadgroup SRAM once per threadgroup, then decode one
// byte at a time through four threadgroup loads per uint32.
//
// Bitwise parity contract: E2M1 values {0,+-0.5,+-1,+-1.5,+-2,+-3,+-4,+-6} are
// exactly representable in fp16. The staged entries are constructed directly as
// fp16 bit patterns (including the negative-zero sign bit), converted back to
// fp32 before use, and then fed into the identical float4/dot/fma value sequence
// as ink_linear_sf4_mv1/_mv. fp16->fp32 conversion is exact for every table entry,
// so the fp32 operands reaching the multiplies are bit-identical to the stock path.
static inline half sf4_e2m1_hbits(uint c) {
    const uint mag = c & 7u;
    // mag 0 -> 0.0, mag 1 -> 0.5; mag >= 2 -> (1 + 0.5*(mag&1)) * 2^((mag>>1)-1).
    const ushort bits = (mag == 0u) ? ushort(0u)
                      : (mag == 1u) ? ushort(0x3800u)
                      : ushort(((14u + (mag >> 1)) << 10) | ((mag & 1u) << 9));
    return as_type<half>(ushort(bits | ushort((c & 8u) << 12)));
}

static inline void sf4_stage_pair_lut(threadgroup half2* lut, uint tid) {
    // One 4B entry per thread covers all 256 entries exactly once before the barrier.
    // The strided loop also stays correct if a future dispatch changes the tg size.
    for (uint i = tid; i < 256u; i += 256u) {
        lut[i] = half2(sf4_e2m1_hbits(i & 15u), sf4_e2m1_hbits(i >> 4));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Decode one 16-weight SF4 block through the staged byte-indexed pair LUT.
// Nibble order and vector order are identical to sf4_block16(): low nibble first,
// bytes ascending inside bg.x then bg.y.
static inline void sf4_block16_tglut(uint2 bg, threadgroup const half2* lut,
                                     thread float4& w0, thread float4& w1,
                                     thread float4& w2, thread float4& w3) {
    const float2 b00 = float2(lut[bg.x & 255u]);
    const float2 b01 = float2(lut[(bg.x >> 8) & 255u]);
    const float2 b02 = float2(lut[(bg.x >> 16) & 255u]);
    const float2 b03 = float2(lut[bg.x >> 24]);
    const float2 b10 = float2(lut[bg.y & 255u]);
    const float2 b11 = float2(lut[(bg.y >> 8) & 255u]);
    const float2 b12 = float2(lut[(bg.y >> 16) & 255u]);
    const float2 b13 = float2(lut[bg.y >> 24]);
    w0 = float4(b00.x, b00.y, b01.x, b01.y);
    w1 = float4(b02.x, b02.y, b03.x, b03.y);
    w2 = float4(b10.x, b10.y, b11.x, b11.y);
    w3 = float4(b12.x, b12.y, b13.x, b13.y);
}

// M=1 threadgroup-LUT variant: same dispatch shape, row/lane schedule, and fp32
// arithmetic sequence as ink_linear_sf4_mv1.
kernel void ink_linear_sf4_tglut_mv1(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant int& N       [[buffer(3)]],
    constant int& K       [[buffer(4)]],
    constant int& M       [[buffer(5)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    (void)M;
    threadgroup half2 lut[256];
    sf4_stage_pair_lut(lut, tid);
    const uint sg = tid >> 5, lane = tid & 31;
    const int row0 = int(tg) * 32 + int(sg) * 4;
    if (row0 >= N) return;
    const bool h1 = (row0 + 1) < N, h2 = (row0 + 2) < N, h3 = (row0 + 3) < N;
    device const float* hdr = (device const float*)W;
    const float outer = hdr[0] / hdr[1];
    const int Kc = K >> 1, Ks = K >> 4;
    device const uchar* p_base = W + 16;
    device const uchar* s_base = p_base + (size_t)N * Kc;
    device const uint2* q0p = (device const uint2*)(p_base + (size_t)row0 * Kc);
    device const uint2* q1p = (device const uint2*)(p_base + (size_t)(row0 + (h1 ? 1 : 0)) * Kc);
    device const uint2* q2p = (device const uint2*)(p_base + (size_t)(row0 + (h2 ? 2 : 0)) * Kc);
    device const uint2* q3p = (device const uint2*)(p_base + (size_t)(row0 + (h3 ? 3 : 0)) * Kc);
    device const uchar* s0p = s_base + (size_t)row0 * Ks;
    device const uchar* s1p = s_base + (size_t)(row0 + (h1 ? 1 : 0)) * Ks;
    device const uchar* s2p = s_base + (size_t)(row0 + (h2 ? 2 : 0)) * Ks;
    device const uchar* s3p = s_base + (size_t)(row0 + (h3 ? 3 : 0)) * Ks;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int b = int(lane); b < Ks; b += 32) {
        device const float4* xp = (device const float4*)(X + b * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        {
            float4 wg0, wg1, wg2, wg3;
            sf4_block16_tglut(q0p[b], lut, wg0, wg1, wg2, wg3);
            a0 = fma(e4m3_to_f32(s0p[b]) * outer, dot(wg0, x0) + dot(wg1, x1) + dot(wg2, x2) + dot(wg3, x3), a0);
        }
        if (h1) {
            float4 wg0, wg1, wg2, wg3;
            sf4_block16_tglut(q1p[b], lut, wg0, wg1, wg2, wg3);
            a1 = fma(e4m3_to_f32(s1p[b]) * outer, dot(wg0, x0) + dot(wg1, x1) + dot(wg2, x2) + dot(wg3, x3), a1);
        }
        if (h2) {
            float4 wg0, wg1, wg2, wg3;
            sf4_block16_tglut(q2p[b], lut, wg0, wg1, wg2, wg3);
            a2 = fma(e4m3_to_f32(s2p[b]) * outer, dot(wg0, x0) + dot(wg1, x1) + dot(wg2, x2) + dot(wg3, x3), a2);
        }
        if (h3) {
            float4 wg0, wg1, wg2, wg3;
            sf4_block16_tglut(q3p[b], lut, wg0, wg1, wg2, wg3);
            a3 = fma(e4m3_to_f32(s3p[b]) * outer, dot(wg0, x0) + dot(wg1, x1) + dot(wg2, x2) + dot(wg3, x3), a3);
        }
    }
    const float v0 = simd_sum(a0);
    const float v1 = simd_sum(a1);
    const float v2 = simd_sum(a2);
    const float v3 = simd_sum(a3);
    if (lane == 0) {
        Y[row0] = v0;
        if (h1) Y[row0 + 1] = v1;
        if (h2) Y[row0 + 2] = v2;
        if (h3) Y[row0 + 3] = v3;
    }
}

// M>=2 threadgroup-LUT variant: same dispatch shape, row/lane schedule, and fp32
// arithmetic sequence as ink_linear_sf4_mv.
kernel void ink_linear_sf4_tglut_mv(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant int& N       [[buffer(3)]],
    constant int& K       [[buffer(4)]],
    constant int& M       [[buffer(5)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    threadgroup half2 lut[256];
    sf4_stage_pair_lut(lut, tid);
    const uint sg = tid >> 5, lane = tid & 31;
    const int row0 = int(tg) * 16 + int(sg) * 2;
    if (row0 >= N) return;
    const bool has1 = (row0 + 1) < N;
    device const float* hdr = (device const float*)W;
    const float outer = hdr[0] / hdr[1];
    const int Kc = K >> 1, Ks = K >> 4;
    device const uchar* p_base = W + 16;
    device const uchar* s_base = p_base + (size_t)N * Kc;
    device const uint2* q0p = (device const uint2*)(p_base + (size_t)row0 * Kc);
    device const uint2* q1p = (device const uint2*)(p_base + (size_t)(row0 + (has1 ? 1 : 0)) * Kc);
    device const uchar* s0p = s_base + (size_t)row0 * Ks;
    device const uchar* s1p = s_base + (size_t)(row0 + (has1 ? 1 : 0)) * Ks;

    if (M <= 8) {
        float a0[8] = {0,0,0,0,0,0,0,0}, a1[8] = {0,0,0,0,0,0,0,0};
        for (int b = int(lane); b < Ks; b += 32) {
            float4 w00, w01, w02, w03, w10, w11, w12, w13;
            sf4_block16_tglut(q0p[b], lut, w00, w01, w02, w03);
            const float sc0 = e4m3_to_f32(s0p[b]) * outer;
            float sc1 = 0.0f;
            if (has1) { sf4_block16_tglut(q1p[b], lut, w10, w11, w12, w13); sc1 = e4m3_to_f32(s1p[b]) * outer; }
            #pragma unroll 8
            for (int i = 0; i < M; ++i) {
                device const float4* xp = (device const float4*)(X + (size_t)i * K + b * 16);
                const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                a0[i] = fma(sc0, dot(w00, x0) + dot(w01, x1) + dot(w02, x2) + dot(w03, x3), a0[i]);
                if (has1) a1[i] = fma(sc1, dot(w10, x0) + dot(w11, x1) + dot(w12, x2) + dot(w13, x3), a1[i]);
            }
        }
        for (int i = 0; i < M; ++i) {
            const float v0 = simd_sum(a0[i]);
            const float v1 = simd_sum(a1[i]);
            if (lane == 0) {
                Y[(size_t)i * N + row0] = v0;
                if (has1) Y[(size_t)i * N + row0 + 1] = v1;
            }
        }
        return;
    }

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mm = min(4, M - m0);
        float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0};
        for (int b = int(lane); b < Ks; b += 32) {
            float4 w00, w01, w02, w03, w10, w11, w12, w13;
            sf4_block16_tglut(q0p[b], lut, w00, w01, w02, w03);
            const float sc0 = e4m3_to_f32(s0p[b]) * outer;
            float sc1 = 0.0f;
            if (has1) { sf4_block16_tglut(q1p[b], lut, w10, w11, w12, w13); sc1 = e4m3_to_f32(s1p[b]) * outer; }
            for (int i = 0; i < mm; ++i) {
                device const float4* xp = (device const float4*)(X + (size_t)(m0 + i) * K + b * 16);
                const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                a0[i] = fma(sc0, dot(w00, x0) + dot(w01, x1) + dot(w02, x2) + dot(w03, x3), a0[i]);
                if (has1) a1[i] = fma(sc1, dot(w10, x0) + dot(w11, x1) + dot(w12, x2) + dot(w13, x3), a1[i]);
            }
        }
        for (int i = 0; i < mm; ++i) {
            const float v0 = simd_sum(a0[i]);
            const float v1 = simd_sum(a1[i]);
            if (lane == 0) {
                Y[(size_t)(m0 + i) * N + row0] = v0;
                if (has1) Y[(size_t)(m0 + i) * N + row0 + 1] = v1;
            }
        }
    }
}


struct InkExpertDev {
    ulong body_off;
    uint dn_off;
    uchar gu_code;
    uchar dn_code;
    ushort chunk_idx;
};

static inline device const uchar* ink_sec4_ptr(
    ushort cidx,
    device const uchar* s0,
    device const uchar* s1,
    device const uchar* s2,
    device const uchar* s3) {
    if (cidx == 0u) return s0;
    if (cidx == 1u) return s1;
    if (cidx == 2u) return s2;
    return s3;
}

// ============================================================================
// 4A. Native Lossless GGUF_RAW (code=20) Decoders (All 10+ Unsloth GGUF Quants!)
//     Q4_K (12), Q5_K (13), Q6_K (14), Q8_0 (8), IQ4_XS (23), IQ3_XXS (18),
//     IQ4_NL (20), Q4_0 (2), Q3_K (11), Q2_K (10), MXFP4 (39), BF16/F16/F32
// ============================================================================
struct InkGgufExpertHeader {
    uint magic;      // 0x47475546 ('GGUF')
    uint gu_type;    // ggml_type for gate/up
    uint dn_type;    // ggml_type for down
    uint flags;      // bit 0: 1=interleaved, 0=split [gate 0..F-1, up F..2F-1]
    float gate_scale;
    float up_scale;
    float dn_scale;
    uint reserved;
};

constant float kIq4NlF32[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};

constant uchar kIq3XxsSigns[128] = {
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255
};

constant uint kIq3XxsGrid[256] = {
    0x04040404u, 0x04040414u, 0x04040424u, 0x04040c0cu, 0x04040c1cu, 0x04040c3eu, 0x04041404u, 0x04041414u,
    0x04041c0cu, 0x04042414u, 0x04043e1cu, 0x04043e2cu, 0x040c040cu, 0x040c041cu, 0x040c0c04u, 0x040c0c14u,
    0x040c140cu, 0x040c142cu, 0x040c1c04u, 0x040c1c14u, 0x040c240cu, 0x040c2c24u, 0x040c3e04u, 0x04140404u,
    0x04140414u, 0x04140424u, 0x04140c0cu, 0x04141404u, 0x04141414u, 0x04141c0cu, 0x04141c1cu, 0x04141c3eu,
    0x04142c0cu, 0x04142c3eu, 0x04143e2cu, 0x041c040cu, 0x041c043eu, 0x041c0c04u, 0x041c0c14u, 0x041c142cu,
    0x041c3e04u, 0x04240c1cu, 0x04241c3eu, 0x04242424u, 0x04242c3eu, 0x04243e1cu, 0x04243e2cu, 0x042c040cu,
    0x042c043eu, 0x042c1c14u, 0x042c2c14u, 0x04341c2cu, 0x04343424u, 0x043e0c04u, 0x043e0c24u, 0x043e0c34u,
    0x043e241cu, 0x043e340cu, 0x0c04040cu, 0x0c04041cu, 0x0c040c04u, 0x0c040c14u, 0x0c04140cu, 0x0c04141cu,
    0x0c041c04u, 0x0c041c14u, 0x0c041c24u, 0x0c04243eu, 0x0c042c04u, 0x0c0c0404u, 0x0c0c0414u, 0x0c0c0c0cu,
    0x0c0c1404u, 0x0c0c1414u, 0x0c14040cu, 0x0c14041cu, 0x0c140c04u, 0x0c140c14u, 0x0c14140cu, 0x0c141c04u,
    0x0c143e14u, 0x0c1c0404u, 0x0c1c0414u, 0x0c1c1404u, 0x0c1c1c0cu, 0x0c1c2434u, 0x0c1c3434u, 0x0c24040cu,
    0x0c24042cu, 0x0c242c04u, 0x0c2c1404u, 0x0c2c1424u, 0x0c2c2434u, 0x0c2c3e0cu, 0x0c34042cu, 0x0c3e1414u,
    0x0c3e2404u, 0x14040404u, 0x14040414u, 0x14040c0cu, 0x14040c1cu, 0x14041404u, 0x14041414u, 0x14041434u,
    0x14041c0cu, 0x14042414u, 0x140c040cu, 0x140c041cu, 0x140c042cu, 0x140c0c04u, 0x140c0c14u, 0x140c140cu,
    0x140c1c04u, 0x140c341cu, 0x140c343eu, 0x140c3e04u, 0x14140404u, 0x14140414u, 0x14140c0cu, 0x14140c3eu,
    0x14141404u, 0x14141414u, 0x14141c3eu, 0x14142404u, 0x14142c2cu, 0x141c040cu, 0x141c0c04u, 0x141c0c24u,
    0x141c3e04u, 0x141c3e24u, 0x14241c2cu, 0x14242c1cu, 0x142c041cu, 0x142c143eu, 0x142c240cu, 0x142c3e24u,
    0x143e040cu, 0x143e041cu, 0x143e0c34u, 0x143e242cu, 0x1c04040cu, 0x1c040c04u, 0x1c040c14u, 0x1c04140cu,
    0x1c04141cu, 0x1c042c04u, 0x1c04342cu, 0x1c043e14u, 0x1c0c0404u, 0x1c0c0414u, 0x1c0c1404u, 0x1c0c1c0cu,
    0x1c0c2424u, 0x1c0c2434u, 0x1c14040cu, 0x1c14041cu, 0x1c140c04u, 0x1c14142cu, 0x1c142c14u, 0x1c143e14u,
    0x1c1c0c0cu, 0x1c1c1c1cu, 0x1c241c04u, 0x1c24243eu, 0x1c243e14u, 0x1c2c0404u, 0x1c2c0434u, 0x1c2c1414u,
    0x1c2c2c2cu, 0x1c340c24u, 0x1c341c34u, 0x1c34341cu, 0x1c3e1c1cu, 0x1c3e3404u, 0x24040424u, 0x24040c3eu,
    0x24041c2cu, 0x24041c3eu, 0x24042c1cu, 0x24042c3eu, 0x240c3e24u, 0x24141404u, 0x24141c3eu, 0x24142404u,
    0x24143404u, 0x24143434u, 0x241c043eu, 0x241c242cu, 0x24240424u, 0x24242c0cu, 0x24243424u, 0x242c142cu,
    0x242c241cu, 0x242c3e04u, 0x243e042cu, 0x243e0c04u, 0x243e0c14u, 0x243e1c04u, 0x2c040c14u, 0x2c04240cu,
    0x2c043e04u, 0x2c0c0404u, 0x2c0c0434u, 0x2c0c1434u, 0x2c0c2c2cu, 0x2c140c24u, 0x2c141c14u, 0x2c143e14u,
    0x2c1c0414u, 0x2c1c2c1cu, 0x2c240c04u, 0x2c24141cu, 0x2c24143eu, 0x2c243e14u, 0x2c2c0414u, 0x2c2c1c0cu,
    0x2c342c04u, 0x2c3e1424u, 0x2c3e2414u, 0x34041424u, 0x34042424u, 0x34042434u, 0x34043424u, 0x340c140cu,
    0x340c340cu, 0x34140c3eu, 0x34143424u, 0x341c1c04u, 0x341c1c34u, 0x34242424u, 0x342c042cu, 0x342c2c14u,
    0x34341c1cu, 0x343e041cu, 0x343e140cu, 0x3e04041cu, 0x3e04042cu, 0x3e04043eu, 0x3e040c04u, 0x3e041c14u,
    0x3e042c14u, 0x3e0c1434u, 0x3e0c2404u, 0x3e140c14u, 0x3e14242cu, 0x3e142c14u, 0x3e1c0404u, 0x3e1c0c2cu,
    0x3e1c1c1cu, 0x3e1c3404u, 0x3e24140cu, 0x3e24240cu, 0x3e2c0404u, 0x3e2c0414u, 0x3e2c1424u, 0x3e341c04u
};

static inline size_t gguf_row_bytes_m(uint t, int K) {
    if (t == 12u) return (size_t)(K >> 8) * 144ul;
    if (t == 13u) return (size_t)(K >> 8) * 176ul;
    if (t == 14u) return (size_t)(K >> 8) * 210ul;
    if (t == 8u)  return (size_t)(K >> 5) * 34ul;
    if (t == 23u) return (size_t)(K >> 8) * 136ul;
    if (t == 18u) return (size_t)(K >> 8) * 98ul;
    if (t == 20u || t == 2u) return (size_t)(K >> 5) * 18ul;
    if (t == 11u) return (size_t)(K >> 8) * 110ul;
    if (t == 10u) return (size_t)(K >> 8) * 84ul;
    if (t == 39u) return (size_t)(K >> 5) * 17ul;
    if (t == 1u || t == 30u) return (size_t)K * 2ul;
    if (t == 0u)  return (size_t)K * 4ul;
    return 0ul;
}

static inline float gguf_q3k_scale(device const uchar* sc, int is) {
    int s = 0;
    if (is < 4)       s = int(sc[is] & 0xFu) | (int((sc[8 + is] >> 0) & 3u) << 4);
    else if (is < 8)  s = int(sc[is] & 0xFu) | (int((sc[8 + (is - 4)] >> 2) & 3u) << 4);
    else if (is < 12) s = int(sc[is - 8] >> 4) | (int((sc[8 + (is - 8)] >> 4) & 3u) << 4);
    else              s = int(sc[is - 8] >> 4) | (int((sc[8 + (is - 12)] >> 6) & 3u) << 4);
    return float(s - 32);
}

// Decode 8 consecutive weights starting at 8-aligned `col` from a single GGUF row into float4 w0, w1
static inline void gguf_decode_8(uint t, device const uchar* row, int col, thread float4& w0, thread float4& w1) {
    if (t == 12u) {  // Q4_K: 256 elems = 144 B
        const int b = col >> 8, idx = col & 255;
        device const uchar* blk = row + (size_t)b * 144ul;
        const float d = float(as_type<half>(ld16(blk)));
        const float dmin = float(as_type<half>(ld16(blk + 2)));
        device const uchar* sc = blk + 4;
        device const uchar* qs = blk + 16;
        const int j64 = idx >> 6, in64 = idx & 63, sub = j64 * 2 + (in64 >> 5);
        uchar sd, sm;
        if (sub < 4) { sd = sc[sub] & 63u; sm = sc[sub + 4] & 63u; }
        else { sd = (sc[sub + 4] & 0xFu) | ((sc[sub - 4] >> 6) << 4); sm = (sc[sub + 4] >> 4) | ((sc[sub] >> 6) << 4); }
        const float dl = d * float(sd), ml = -dmin * float(sm);
        device const uchar* qp = qs + j64 * 32 + (in64 & 31);
        if (in64 < 32) {
            w0 = float4(float(qp[0] & 15u), float(qp[1] & 15u), float(qp[2] & 15u), float(qp[3] & 15u)) * dl + ml;
            w1 = float4(float(qp[4] & 15u), float(qp[5] & 15u), float(qp[6] & 15u), float(qp[7] & 15u)) * dl + ml;
        } else {
            w0 = float4(float(qp[0] >> 4), float(qp[1] >> 4), float(qp[2] >> 4), float(qp[3] >> 4)) * dl + ml;
            w1 = float4(float(qp[4] >> 4), float(qp[5] >> 4), float(qp[6] >> 4), float(qp[7] >> 4)) * dl + ml;
        }
    } else if (t == 13u) {  // Q5_K: 256 elems = 176 B
        const int b = col >> 8, idx = col & 255;
        device const uchar* blk = row + (size_t)b * 176ul;
        const float d = float(as_type<half>(ld16(blk)));
        const float dmin = float(as_type<half>(ld16(blk + 2)));
        device const uchar* sc = blk + 4;
        device const uchar* qh = blk + 16;
        device const uchar* qs = blk + 48;
        const int j64 = idx >> 6, in64 = idx & 63, sub = j64 * 2 + (in64 >> 5), l = in64 & 31;
        uchar sd, sm;
        if (sub < 4) { sd = sc[sub] & 63u; sm = sc[sub + 4] & 63u; }
        else { sd = (sc[sub + 4] & 0xFu) | ((sc[sub - 4] >> 6) << 4); sm = (sc[sub + 4] >> 4) | ((sc[sub] >> 6) << 4); }
        const float dl = d * float(sd), ml = -dmin * float(sm);
        device const uchar* qp = qs + j64 * 32 + l;
        device const uchar* hp = qh + l;
        const uint sh = (in64 < 32) ? 0u : 4u;
        float qv[8];
        for (int k = 0; k < 8; ++k) {
            const uint ql = (uint(qp[k]) >> sh) & 15u;
            const uint hb = (uint(hp[k]) >> uint(sub)) & 1u;
            qv[k] = float(ql | (hb << 4)) * dl + ml;
        }
        w0 = float4(qv[0], qv[1], qv[2], qv[3]);
        w1 = float4(qv[4], qv[5], qv[6], qv[7]);
    } else if (t == 14u) {  // Q6_K: 256 elems = 210 B
        const int b = col >> 8, idx = col & 255;
        device const uchar* blk = row + (size_t)b * 210ul;
        const float d = float(as_type<half>(ld16(blk + 208)));
        const int hf = idx >> 7, r = idx & 127, qg = r >> 5, l = r & 31, is = l >> 4;
        device const uchar* qlh = blk + hf * 64 + ((qg & 1) ? 32 : 0) + l;
        device const uchar* qhh = blk + 128 + hf * 32 + l;
        device const char* sch = (device const char*)(blk + 192 + hf * 8);
        const float dl = d * float(sch[is + qg * 2]);
        const uint qsh = (qg >= 2) ? 4u : 0u;
        const uint hsh = uint(qg * 2);
        float qv[8];
        for (int k = 0; k < 8; ++k) {
            const int q = int(((uint(qlh[k]) >> qsh) & 15u) | (((uint(qhh[k]) >> hsh) & 3u) << 4)) - 32;
            qv[k] = dl * float(q);
        }
        w0 = float4(qv[0], qv[1], qv[2], qv[3]);
        w1 = float4(qv[4], qv[5], qv[6], qv[7]);
    } else if (t == 8u) {  // Q8_0: 32 elems = 34 B
        const int b = col >> 5, in32 = col & 31;
        device const uchar* blk = row + (size_t)b * 34ul;
        const float d = float(as_type<half>(ld16(blk)));
        device const char* qs = (device const char*)(blk + 2 + in32);
        w0 = float4(float(qs[0]), float(qs[1]), float(qs[2]), float(qs[3])) * d;
        w1 = float4(float(qs[4]), float(qs[5]), float(qs[6]), float(qs[7])) * d;
    } else if (t == 23u) {  // IQ4_XS: 256 elems = 136 B
        const int b = col >> 8, idx = col & 255;
        device const uchar* blk = row + (size_t)b * 136ul;
        const float d = float(as_type<half>(ld16(blk)));
        const ushort sh = ld16(blk + 2);
        device const uchar* sl = blk + 4;
        device const uchar* qs = blk + 8;
        const int ib = idx >> 5, in32 = idx & 31;
        const int ls = int((sl[ib >> 1] >> (4 * (ib & 1))) & 15u) | (int((sh >> (2 * ib)) & 3u) << 4);
        const float dl = d * float(ls - 32);
        device const uchar* qp = qs + ib * 16 + (in32 & 15);
        if (in32 < 16) {
            w0 = float4(kIq4NlF32[qp[0] & 15u], kIq4NlF32[qp[1] & 15u], kIq4NlF32[qp[2] & 15u], kIq4NlF32[qp[3] & 15u]) * dl;
            w1 = float4(kIq4NlF32[qp[4] & 15u], kIq4NlF32[qp[5] & 15u], kIq4NlF32[qp[6] & 15u], kIq4NlF32[qp[7] & 15u]) * dl;
        } else {
            w0 = float4(kIq4NlF32[qp[0] >> 4], kIq4NlF32[qp[1] >> 4], kIq4NlF32[qp[2] >> 4], kIq4NlF32[qp[3] >> 4]) * dl;
            w1 = float4(kIq4NlF32[qp[4] >> 4], kIq4NlF32[qp[5] >> 4], kIq4NlF32[qp[6] >> 4], kIq4NlF32[qp[7] >> 4]) * dl;
        }
    } else if (t == 18u) {  // IQ3_XXS: 256 elems = 98 B
        const int b = col >> 8, idx = col & 255;
        device const uchar* blk = row + (size_t)b * 98ul;
        const float d = float(as_type<half>(ld16(blk)));
        device const uchar* qs = blk + 2;
        device const uchar* ss = blk + 66;
        const int ib32 = idx >> 5, l = (idx & 31) >> 3;
        const uint aux32 = uint(ss[4 * ib32 + 0]) | (uint(ss[4 * ib32 + 1]) << 8) |
                           (uint(ss[4 * ib32 + 2]) << 16) | (uint(ss[4 * ib32 + 3]) << 24);
        const float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
        const uchar signs = kIq3XxsSigns[(aux32 >> uint(7 * l)) & 127u];
        const uint g1 = kIq3XxsGrid[qs[ib32 * 8 + 2 * l + 0]];
        const uint g2 = kIq3XxsGrid[qs[ib32 * 8 + 2 * l + 1]];
        w0 = float4(
            float((g1 >>  0) & 255u) * ((signs &   1u) ? -db : db),
            float((g1 >>  8) & 255u) * ((signs &   2u) ? -db : db),
            float((g1 >> 16) & 255u) * ((signs &   4u) ? -db : db),
            float((g1 >> 24) & 255u) * ((signs &   8u) ? -db : db));
        w1 = float4(
            float((g2 >>  0) & 255u) * ((signs &  16u) ? -db : db),
            float((g2 >>  8) & 255u) * ((signs &  32u) ? -db : db),
            float((g2 >> 16) & 255u) * ((signs &  64u) ? -db : db),
            float((g2 >> 24) & 255u) * ((signs & 128u) ? -db : db));
    } else if (t == 20u) {  // IQ4_NL: 32 elems = 18 B
        const int b = col >> 5, in32 = col & 31;
        device const uchar* blk = row + (size_t)b * 18ul;
        const float d = float(as_type<half>(ld16(blk)));
        device const uchar* qp = blk + 2 + (in32 & 15);
        if (in32 < 16) {
            w0 = float4(kIq4NlF32[qp[0] & 15u], kIq4NlF32[qp[1] & 15u], kIq4NlF32[qp[2] & 15u], kIq4NlF32[qp[3] & 15u]) * d;
            w1 = float4(kIq4NlF32[qp[4] & 15u], kIq4NlF32[qp[5] & 15u], kIq4NlF32[qp[6] & 15u], kIq4NlF32[qp[7] & 15u]) * d;
        } else {
            w0 = float4(kIq4NlF32[qp[0] >> 4], kIq4NlF32[qp[1] >> 4], kIq4NlF32[qp[2] >> 4], kIq4NlF32[qp[3] >> 4]) * d;
            w1 = float4(kIq4NlF32[qp[4] >> 4], kIq4NlF32[qp[5] >> 4], kIq4NlF32[qp[6] >> 4], kIq4NlF32[qp[7] >> 4]) * d;
        }
    } else if (t == 2u) {  // Q4_0: 32 elems = 18 B
        const int b = col >> 5, in32 = col & 31;
        device const uchar* blk = row + (size_t)b * 18ul;
        const float d = float(as_type<half>(ld16(blk)));
        device const uchar* qp = blk + 2 + (in32 & 15);
        if (in32 < 16) {
            w0 = (float4(float(qp[0] & 15u), float(qp[1] & 15u), float(qp[2] & 15u), float(qp[3] & 15u)) - 8.0f) * d;
            w1 = (float4(float(qp[4] & 15u), float(qp[5] & 15u), float(qp[6] & 15u), float(qp[7] & 15u)) - 8.0f) * d;
        } else {
            w0 = (float4(float(qp[0] >> 4), float(qp[1] >> 4), float(qp[2] >> 4), float(qp[3] >> 4)) - 8.0f) * d;
            w1 = (float4(float(qp[4] >> 4), float(qp[5] >> 4), float(qp[6] >> 4), float(qp[7] >> 4)) - 8.0f) * d;
        }
    } else if (t == 11u) {  // Q3_K: 256 elems = 110 B
        const int b = col >> 8, idx = col & 255;
        device const uchar* blk = row + (size_t)b * 110ul;
        device const uchar* hm = blk;
        device const uchar* qs = blk + 32;
        device const uchar* sc = blk + 96;
        const float d_all = float(as_type<half>(ld16(blk + 108)));
        const int n128 = idx >> 7, in128 = idx & 127, j = in128 >> 5, l32 = in128 & 31;
        const int is = n128 * 8 + j * 2 + (l32 >> 4);
        const float dl = d_all * gguf_q3k_scale(sc, is);
        const uint shift = uint(j * 2);
        const uchar mask = uchar(1u << uint(n128 * 4 + j));
        device const uchar* qp = qs + n128 * 32 + l32;
        device const uchar* hp = hm + l32;
        float qv[8];
        for (int k = 0; k < 8; ++k) {
            const int q2 = int((qp[k] >> shift) & 3u);
            const int hbit = (hp[k] & mask) ? 0 : 4;
            qv[k] = dl * float(q2 - hbit);
        }
        w0 = float4(qv[0], qv[1], qv[2], qv[3]);
        w1 = float4(qv[4], qv[5], qv[6], qv[7]);
    } else if (t == 10u) {  // Q2_K: 256 elems = 84 B
        const int b = col >> 8, idx = col & 255;
        device const uchar* blk = row + (size_t)b * 84ul;
        device const uchar* sc = blk;
        device const uchar* qs = blk + 16;
        const float d = float(as_type<half>(ld16(blk + 80)));
        const float dmin = float(as_type<half>(ld16(blk + 82)));
        const int n128 = idx >> 7, in128 = idx & 127, j = in128 >> 5, l32 = in128 & 31;
        const int is = n128 * 8 + j * 2 + (l32 >> 4);
        const uchar scb = sc[is];
        const float dl = d * float(scb & 15u), ml = -dmin * float(scb >> 4);
        const uint shift = uint(j * 2);
        device const uchar* qp = qs + n128 * 32 + l32;
        w0 = float4(float((qp[0] >> shift) & 3u), float((qp[1] >> shift) & 3u), float((qp[2] >> shift) & 3u), float((qp[3] >> shift) & 3u)) * dl + ml;
        w1 = float4(float((qp[4] >> shift) & 3u), float((qp[5] >> shift) & 3u), float((qp[6] >> shift) & 3u), float((qp[7] >> shift) & 3u)) * dl + ml;
    } else if (t == 39u) {  // MXFP4: 32 elems = 17 B
        const int b = col >> 5, in32 = col & 31;
        device const uchar* blk = row + (size_t)b * 17ul;
        const uint e = blk[0];
        const float d = (e < 2u) ? as_type<float>(0x00200000u << e) : as_type<float>((e - 1u) << 23);
        const float d2 = 2.0f * d;
        device const uchar* qp = blk + 1 + (in32 & 15);
        if (in32 < 16) {
            w0 = float4(kE2M1[qp[0] & 15u], kE2M1[qp[1] & 15u], kE2M1[qp[2] & 15u], kE2M1[qp[3] & 15u]) * d2;
            w1 = float4(kE2M1[qp[4] & 15u], kE2M1[qp[5] & 15u], kE2M1[qp[6] & 15u], kE2M1[qp[7] & 15u]) * d2;
        } else {
            w0 = float4(kE2M1[qp[0] >> 4], kE2M1[qp[1] >> 4], kE2M1[qp[2] >> 4], kE2M1[qp[3] >> 4]) * d2;
            w1 = float4(kE2M1[qp[4] >> 4], kE2M1[qp[5] >> 4], kE2M1[qp[6] >> 4], kE2M1[qp[7] >> 4]) * d2;
        }
    } else if (t == 30u) {  // BF16
        device const ushort* wp = (device const ushort*)(row + (size_t)col * 2ul);
        w0 = float4(as_type<float>(uint(wp[0]) << 16), as_type<float>(uint(wp[1]) << 16), as_type<float>(uint(wp[2]) << 16), as_type<float>(uint(wp[3]) << 16));
        w1 = float4(as_type<float>(uint(wp[4]) << 16), as_type<float>(uint(wp[5]) << 16), as_type<float>(uint(wp[6]) << 16), as_type<float>(uint(wp[7]) << 16));
    } else if (t == 1u) {   // F16
        device const half* wp = (device const half*)(row + (size_t)col * 2ul);
        w0 = float4(wp[0], wp[1], wp[2], wp[3]);
        w1 = float4(wp[4], wp[5], wp[6], wp[7]);
    } else if (t == 0u) {   // F32
        device const float4* wp = (device const float4*)(row + (size_t)col * 4ul);
        w0 = wp[0]; w1 = wp[1];
    } else {
        w0 = float4(0.0f); w1 = float4(0.0f);
    }
}

// Vectorized activation-reusing GGUF_RAW w13 dot (32 lanes/row, 288*8 = 2304 exact -> 9 iters/lane, ZERO IDLE LANES!)
static inline void gguf_w13_chunk(
    device const uchar* body, int r, device const float* x_in,
    thread const uint* tk, int mm, int lane, thread float* ag, thread float* au) {
    device const InkGgufExpertHeader* hdr = (device const InkGgufExpertHeader*)body;
    const uint t = hdr->gu_type;
    const size_t rb = gguf_row_bytes_m(t, 2304);
    const bool interlv = (hdr->flags & 1u) != 0u;
    device const uchar* base = body + 32;
    device const uchar* rg = base + (size_t)(interlv ? (2 * r) : r) * rb;
    device const uchar* ru = base + (size_t)(interlv ? (2 * r + 1) : (1152 + r)) * rb;
    const float gs = hdr->gate_scale, us = hdr->up_scale;
    for (int u = lane; u < 288; u += 32) {
        const int col = u << 3;
        float4 wg0, wg1, wu0, wu1;
        gguf_decode_8(t, rg, col, wg0, wg1);
        gguf_decode_8(t, ru, col, wu0, wu1);
        for (int i = 0; i < mm; ++i) {
            device const float4* xp = (device const float4*)(x_in + ulong(tk[i]) * 2304ul + uint(col));
            const float4 x0 = xp[0], x1 = xp[1];
            ag[i] = fma(gs, dot(wg0, x0) + dot(wg1, x1), ag[i]);
            au[i] = fma(us, dot(wu0, x0) + dot(wu1, x1), au[i]);
        }
    }
}

// Vectorized activation-reusing GGUF_RAW w2 pair dot (32 lanes/pair, 144*8 = 1152)
static inline void gguf_w2_pair(
    device const uchar* body, uint dn_off, int rp, device const float* h_act,
    thread const uint* pid, int mm, int lane, thread float* a0, thread float* a1) {
    device const InkGgufExpertHeader* hdr = (device const InkGgufExpertHeader*)body;
    const uint t = hdr->dn_type;
    const size_t rb = gguf_row_bytes_m(t, 1152);
    device const uchar* base = body + dn_off;
    device const uchar* r0 = base + (size_t)(2 * rp) * rb;
    device const uchar* r1 = r0 + rb;
    const float ds = hdr->dn_scale;
    for (int u = lane; u < 144; u += 32) {
        const int col = u << 3;
        float4 u0, u1, v0, v1;
        gguf_decode_8(t, r0, col, u0, u1);
        gguf_decode_8(t, r1, col, v0, v1);
        for (int i = 0; i < mm; ++i) {
            device const float4* xp = (device const float4*)(h_act + ulong(pid[i]) * 1152ul + uint(col));
            const float4 x0 = xp[0], x1 = xp[1];
            a0[i] = fma(ds, dot(u0, x0) + dot(u1, x1), a0[i]);
            a1[i] = fma(ds, dot(v0, x0) + dot(v1, x1), a1[i]);
        }
    }
}

static inline void decode_sb_gguf_16(device const uchar* row_ptr, uint t, float sc, int col, threadgroup half* dst) {
    float4 w0, w1, w2, w3;
    gguf_decode_8(t, row_ptr, col,     w0, w1);
    gguf_decode_8(t, row_ptr, col + 8, w2, w3);
    *((threadgroup half4*)(dst +  0)) = half4(w0 * sc);
    *((threadgroup half4*)(dst +  4)) = half4(w1 * sc);
    *((threadgroup half4*)(dst +  8)) = half4(w2 * sc);
    *((threadgroup half4*)(dst + 12)) = half4(w3 * sc);
}

kernel void ink_moe_plan(
    device const int* topk_idx [[buffer(0)]],
    constant int& P            [[buffer(1)]],
    device int* uexp           [[buffer(2)]],
    device int* uoff           [[buffer(3)]],
    device int* ucnt           [[buffer(4)]],
    device int* pair_list      [[buffer(5)]],
    device uint* meta          [[buffer(6)]],
    device uint2* tiles        [[buffer(7)]],
    device atomic_uint* done   [[buffer(8)]],   // fused-worker counters + park slots (zeroed here)
    uint e    [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup int sg_u[4];
    threadgroup int sg_p[4];
    threadgroup int sg_t[4];
    int c = 0;
    for (int i = 0; i < P; ++i) if (topk_idx[i] == int(e)) ++c;
    const int has = c > 0 ? 1 : 0;
    const int nt = (c + 31) >> 5;
    const int ex_u = simd_prefix_exclusive_sum(has);
    const int ex_p = simd_prefix_exclusive_sum(c);
    const int ex_t = simd_prefix_exclusive_sum(nt);
    if (lane == 31) { sg_u[sg] = ex_u + has; sg_p[sg] = ex_p + c; sg_t[sg] = ex_t + nt; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int base_u = 0, base_p = 0, base_t = 0;
    for (uint w = 0; w < sg; ++w) { base_u += sg_u[w]; base_p += sg_p[w]; base_t += sg_t[w]; }
    const int pos_u = base_u + ex_u, pos_p = base_p + ex_p, pos_t = base_t + ex_t;
    if (has) {
        uexp[pos_u] = int(e); uoff[pos_u] = pos_p; ucnt[pos_u] = c;
        int k = 0;
        for (int i = 0; i < P; ++i) if (topk_idx[i] == int(e)) pair_list[pos_p + k++] = i;
        for (int ti = 0; ti < nt; ++ti) {
            const int rem = min(32, c - ti * 32);
            tiles[pos_t + ti] = uint2((e << 16) | uint(rem), uint(pos_p + ti * 32));
        }
    }
    if (e == 127) {
        const uint n_uniq = uint(base_u + ex_u + has);
        const uint n_tiles = uint(base_t + ex_t + nt);
        meta[0] = n_uniq; meta[1] = uint(P);
        meta[2] = 144u; meta[3] = n_uniq; meta[4] = 1u;   // 8-row/TG (mx8 gu, sk/gen)
        meta[5] = 72u;  meta[6] = n_uniq; meta[7] = 1u;   // 16-row/TG (sf4 gu, mx8 dn)
        meta[8] = 36u;  meta[9] = n_tiles; meta[10] = 1u; // mm tiles
        meta[11] = 36u; meta[12] = n_uniq; meta[13] = 1u; // 32-pair/TG (sf4 dn)
        meta[14] = 9u;  meta[15] = n_uniq; meta[16] = 1u; // 128-col/TG MMA gu (ink_moe_gu_sk23_mma)
        meta[17] = 9u;  meta[18] = n_uniq; meta[19] = 1u; // 256-col/TG MMA dn (ink_moe_dn_sk23_mma)
        meta[20] = 18u; meta[21] = n_uniq; meta[22] = 1u; // sparse column gu, 2 K-parts x 128-col TG (INK_MOE_SPARSE)
        meta[23] = 9u;  meta[24] = n_uniq; meta[25] = 1u; // sparse fixed-order gu reduce
    }
    if (e == 0u) meta[26] = uint(P);   // sparse hpart pair stride: P pairs this step bound every pid
    for (uint i = e; i < 9504u; i += 128u)   // 132 counters + park[128*72] slots (#megakernel v2)
        atomic_store_explicit(&done[i], 0u, memory_order_relaxed);
}

static inline float moe_sum16(float v) {
    v += simd_shuffle_xor(v, ushort(1));
    v += simd_shuffle_xor(v, ushort(2));
    v += simd_shuffle_xor(v, ushort(4));
    v += simd_shuffle_xor(v, ushort(8));
    return v;
}

static inline float moe_sum8(float v) {
    v += simd_shuffle_xor(v, ushort(1));
    v += simd_shuffle_xor(v, ushort(2));
    v += simd_shuffle_xor(v, ushort(4));
    return v;
}

// Vectorized 64-bit uint2 SF4 w13 (16 lanes/pair -> 144 = 9*16 exact iters, ZERO IDLE LANES!)
template <int STEP>
static inline void sf4_w13_chunk_s(
    device const uchar* body, int r, device const float* x_in,
    thread const uint* tk, int mm, int lane, thread float* ag, thread float* au) {
    device const float* hdr = (device const float*)body;
    const float outer = hdr[0] / hdr[1];
    device const uchar* p_base = body + 16;
    device const uchar* s_base = p_base + 2654208;
    const int rg = 2 * r, ru = 2 * r + 1;
    device const uint2* pg = (device const uint2*)(p_base + (size_t)rg * 1152);
    device const uchar* sg = s_base + (size_t)rg * 144;
    device const uint2* pu = (device const uint2*)(p_base + (size_t)ru * 1152);
    device const uchar* su = s_base + (size_t)ru * 144;

    for (int b = lane; b < 144; b += STEP) {
        const float scg = e4m3_to_f32(sg[b]) * outer;
        const float scu = e4m3_to_f32(su[b]) * outer;
        const uint2 bg = pg[b], bu = pu[b];
        const float4 wg0 = float4(kE2M1[bg.x & 15u], kE2M1[(bg.x >> 4) & 15u], kE2M1[(bg.x >> 8) & 15u], kE2M1[(bg.x >> 12) & 15u]);
        const float4 wg1 = float4(kE2M1[(bg.x >> 16) & 15u], kE2M1[(bg.x >> 20) & 15u], kE2M1[(bg.x >> 24) & 15u], kE2M1[bg.x >> 28]);
        const float4 wg2 = float4(kE2M1[bg.y & 15u], kE2M1[(bg.y >> 4) & 15u], kE2M1[(bg.y >> 8) & 15u], kE2M1[(bg.y >> 12) & 15u]);
        const float4 wg3 = float4(kE2M1[(bg.y >> 16) & 15u], kE2M1[(bg.y >> 20) & 15u], kE2M1[(bg.y >> 24) & 15u], kE2M1[bg.y >> 28]);
        const float4 wu0 = float4(kE2M1[bu.x & 15u], kE2M1[(bu.x >> 4) & 15u], kE2M1[(bu.x >> 8) & 15u], kE2M1[(bu.x >> 12) & 15u]);
        const float4 wu1 = float4(kE2M1[(bu.x >> 16) & 15u], kE2M1[(bu.x >> 20) & 15u], kE2M1[(bu.x >> 24) & 15u], kE2M1[bu.x >> 28]);
        const float4 wu2 = float4(kE2M1[bu.y & 15u], kE2M1[(bu.y >> 4) & 15u], kE2M1[(bu.y >> 8) & 15u], kE2M1[(bu.y >> 12) & 15u]);
        const float4 wu3 = float4(kE2M1[(bu.y >> 16) & 15u], kE2M1[(bu.y >> 20) & 15u], kE2M1[(bu.y >> 24) & 15u], kE2M1[bu.y >> 28]);
        #pragma unroll 4
        for (int i = 0; i < mm; ++i) {
            device const float4* xp = (device const float4*)(x_in + ulong(tk[i]) * 2304ul + uint(b * 16));
            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            ag[i] = fma(scg, dot(wg0, x0) + dot(wg1, x1) + dot(wg2, x2) + dot(wg3, x3), ag[i]);
            au[i] = fma(scu, dot(wu0, x0) + dot(wu1, x1) + dot(wu2, x2) + dot(wu3, x3), au[i]);
        }
    }
}

// Vectorized 64-bit uint2 MX8 w13 (288 chunks of 8 = 9*32 exact iters, ZERO IDLE LANES!)
static inline void mx8_w13_chunk(
    device const uchar* body, int r, device const float* x_in,
    thread const uint* tk, int mm, int lane, thread float* ag, thread float* au) {
    device const uchar* w_base = body;
    device const uchar* s_base = body + 5308416;
    const int rg = 2 * r, ru = 2 * r + 1;
    device const uint2* wg = (device const uint2*)(w_base + (size_t)rg * 2304);
    device const uchar* sg = s_base + (size_t)rg * 72;
    device const uint2* wu = (device const uint2*)(w_base + (size_t)ru * 2304);
    device const uchar* su = s_base + (size_t)ru * 72;

    for (int u = lane; u < 288; u += 32) {
        const int b = u >> 2;
        const float scg = ue8m0_to_f32(sg[b]);
        const float scu = ue8m0_to_f32(su[b]);
        const uint2 gw = wg[u], uw = wu[u];
        const float4 g0 = float4(e4m3_to_f32(gw.x & 255u), e4m3_to_f32((gw.x >> 8) & 255u), e4m3_to_f32((gw.x >> 16) & 255u), e4m3_to_f32(gw.x >> 24));
        const float4 g1 = float4(e4m3_to_f32(gw.y & 255u), e4m3_to_f32((gw.y >> 8) & 255u), e4m3_to_f32((gw.y >> 16) & 255u), e4m3_to_f32(gw.y >> 24));
        const float4 u0 = float4(e4m3_to_f32(uw.x & 255u), e4m3_to_f32((uw.x >> 8) & 255u), e4m3_to_f32((uw.x >> 16) & 255u), e4m3_to_f32(uw.x >> 24));
        const float4 u1 = float4(e4m3_to_f32(uw.y & 255u), e4m3_to_f32((uw.y >> 8) & 255u), e4m3_to_f32((uw.y >> 16) & 255u), e4m3_to_f32(uw.y >> 24));
        for (int i = 0; i < mm; ++i) {
            device const float4* xp = (device const float4*)(x_in + ulong(tk[i]) * 2304ul + uint(u * 8));
            const float4 x0 = xp[0], x1 = xp[1];
            ag[i] = fma(scg, dot(g0, x0) + dot(g1, x1), ag[i]);
            au[i] = fma(scu, dot(u0, x0) + dot(u1, x1), au[i]);
        }
    }
}

template <int F>
static inline void sk_w13_chunk(
    device const uchar* body, int r, device const float* x_in,
    thread const uint* tk, int mm, int lane, thread float* ag, thread float* au) {
    constexpr int SB = sk_sb_bytes(F);
    const size_t rowb = 9ul * SB;
    device const uchar* gu = body + 2304;
    device const uchar* rg = gu + (size_t)(2 * r) * rowb;
    device const uchar* ru = gu + (size_t)(2 * r + 1) * rowb;
    if (F == 2 || F == 3) {
        const int u = lane, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
        for (int unit = lane; unit < 288; unit += 32) {
            const int sbi = unit >> 5;
            device const uchar* bg = rg + (size_t)sbi * SB;
            device const uchar* bu = ru + (size_t)sbi * SB;
            const float effg = float(as_type<half>(ld16(bg))) * (float(bg[2 + g]) * (1.0f / 255.0f));
            const float effu = float(as_type<half>(ld16(bu))) * (float(bu[2 + g]) * (1.0f / 255.0f));
            device const uchar* bgp = bg + 6;
            device const uchar* bup = bu + 6;
            const uchar2 pg = uchar2(bgp[j >> 2], bgp[(j >> 2) + 1]);
            const uchar2 pu = uchar2(bup[j >> 2], bup[(j >> 2) + 1]);
            uint hg = 0, hu = 0;
            if (F == 3) {
                hg = uint((bgp + 64)[j >> 3]);
                hu = uint((bup + 64)[j >> 3]);
            }
            float4 wg0, wg1, wu0, wu1;
            if (F == 2) {
                wg0 = float4(kS2Lut[pg.x]);
                wg1 = float4(kS2Lut[pg.y]);
                wu0 = float4(kS2Lut[pu.x]);
                wu1 = float4(kS2Lut[pu.y]);
            } else {
                wg0 = float4(kS2Lut[pg.x] + kS3Hi[hg & 15u]);
                wg1 = float4(kS2Lut[pg.y] + kS3Hi[hg >> 4]);
                wu0 = float4(kS2Lut[pu.x] + kS3Hi[hu & 15u]);
                wu1 = float4(kS2Lut[pu.y] + kS3Hi[hu >> 4]);
            }
#ifdef INK_MOE_WONLY
            ag[0] += effg * (wg0.x + wg1.y);
            au[0] += effu * (wu0.x + wu1.y);
#else
            for (int i = 0; i < mm; ++i) {
                device const float4* xp = (device const float4*)(x_in + ulong(tk[i]) * 2304ul + uint(sbi * 256 + j));
                const float4 x0 = xp[0], x1 = xp[1];
                ag[i] = fma(effg, dot(wg0, x0) + dot(wg1, x1), ag[i]);
                au[i] = fma(effu, dot(wu0, x0) + dot(wu1, x1), au[i]);
            }
#endif
        }
        return;
    }
    for (int unit = lane; unit < 288; unit += 32) {
        const int sbi = unit >> 5, u = unit & 31, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
        device const uchar* bg = rg + (size_t)sbi * SB;
        device const uchar* bu = ru + (size_t)sbi * SB;
        const float effg = float(as_type<half>(ld16(bg))) * (float(bg[2 + g]) * (1.0f / 255.0f));
        const float effu = float(as_type<half>(ld16(bu))) * (float(bu[2 + g]) * (1.0f / 255.0f));
        float4 wg0, wg1, wu0, wu1;
        sk_w8<F>(bg + 6, j, wg0, wg1);
        sk_w8<F>(bu + 6, j, wu0, wu1);
#ifdef INK_MOE_WONLY
        // weight-stream ablation: fold decode result without token dots (WRONG math, for profiling only)
        ag[0] += effg * (wg0.x + wg1.y);
        au[0] += effu * (wu0.x + wu1.y);
#else
        for (int i = 0; i < mm; ++i) {
            device const float4* xp = (device const float4*)(x_in + ulong(tk[i]) * 2304ul + uint(sbi * 256 + j));
            const float4 x0 = xp[0], x1 = xp[1];
            ag[i] = fma(effg, dot(wg0, x0) + dot(wg1, x1), ag[i]);
            au[i] = fma(effu, dot(wu0, x0) + dot(wu1, x1), au[i]);
        }
#endif
    }
}

// Threadgroup-staged variant of sk_w13_chunk: the x slice for the current superblock is
// cooperatively loaded ONCE per threadgroup into threadgroup memory instead of being re-read
// from device memory by every row's simdgroup. Bit-exact: per-lane accumulation order over
// superblocks is unchanged (sb ascending, same 32-lane unit mapping within each sb).
template <int F>
static inline void sk_w13_chunk_tg(
    device const uchar* body, int r, device const float* x_in,
    thread const uint* tk, int mm, int lane, int tid,
    threadgroup float* sX, thread float* ag, thread float* au) {
    constexpr int SB = sk_sb_bytes(F);
    const size_t rowb = 9ul * SB;
    device const uchar* gu = body + 2304;
    device const uchar* rg = gu + (size_t)(2 * r) * rowb;
    device const uchar* ru = gu + (size_t)(2 * r + 1) * rowb;
    const int u = lane, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
    for (int sbi = 0; sbi < 9; ++sbi) {
        // Cooperative stage: 256 floats per token for this superblock
        for (int t = 0; t < mm; ++t) {
            device const float* xs = x_in + ulong(tk[t]) * 2304ul + uint(sbi * 256);
            for (int cidx = tid; cidx < 256; cidx += 256) sX[t * 256 + cidx] = xs[cidx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const uchar* bg = rg + (size_t)sbi * SB;
        device const uchar* bu = ru + (size_t)sbi * SB;
        const float effg = float(as_type<half>(ld16(bg))) * (float(bg[2 + g]) * (1.0f / 255.0f));
        const float effu = float(as_type<half>(ld16(bu))) * (float(bu[2 + g]) * (1.0f / 255.0f));
        float4 wg0, wg1, wu0, wu1;
        sk_w8<F>(bg + 6, j, wg0, wg1);
        sk_w8<F>(bu + 6, j, wu0, wu1);
        for (int i = 0; i < mm; ++i) {
            threadgroup const float4* xp = (threadgroup const float4*)(sX + i * 256 + j);
            const float4 x0 = xp[0], x1 = xp[1];
            ag[i] = fma(effg, dot(wg0, x0) + dot(wg1, x1), ag[i]);
            au[i] = fma(effu, dot(wu0, x0) + dot(wu1, x1), au[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Compile-time MM-specialized variant: the token loop fully unrolls and the
// accumulators stay in registers. The runtime-mm version forces indexed array
// accesses that Metal keeps in thread-local memory.
template <int F, int MM>
static inline void sk_w13_chunk_mm(
    device const uchar* body, int r, device const float* x_in,
    thread const uint* tk, int lane, thread float* ag, thread float* au) {
    constexpr int SB = sk_sb_bytes(F);
    const size_t rowb = 9ul * SB;
    device const uchar* gu = body + 2304;
    device const uchar* rg = gu + (size_t)(2 * r) * rowb;
    device const uchar* ru = gu + (size_t)(2 * r + 1) * rowb;
    if (F == 2 || F == 3) {
        const int u = lane, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
        for (int unit = lane; unit < 288; unit += 32) {
            const int sbi = unit >> 5;
            device const uchar* bg = rg + (size_t)sbi * SB;
            device const uchar* bu = ru + (size_t)sbi * SB;
            const float effg = float(as_type<half>(ld16(bg))) * (float(bg[2 + g]) * (1.0f / 255.0f));
            const float effu = float(as_type<half>(ld16(bu))) * (float(bu[2 + g]) * (1.0f / 255.0f));
            device const uchar* bgp = bg + 6;
            device const uchar* bup = bu + 6;
            const uchar2 pg = uchar2(bgp[j >> 2], bgp[(j >> 2) + 1]);
            const uchar2 pu = uchar2(bup[j >> 2], bup[(j >> 2) + 1]);
            uint hg = 0, hu = 0;
            if (F == 3) {
                hg = uint((bgp + 64)[j >> 3]);
                hu = uint((bup + 64)[j >> 3]);
            }
            float4 wg0, wg1, wu0, wu1;
            if (F == 2) {
                wg0 = float4(kS2Lut[pg.x]);
                wg1 = float4(kS2Lut[pg.y]);
                wu0 = float4(kS2Lut[pu.x]);
                wu1 = float4(kS2Lut[pu.y]);
            } else {
                wg0 = float4(kS2Lut[pg.x] + kS3Hi[hg & 15u]);
                wg1 = float4(kS2Lut[pg.y] + kS3Hi[hg >> 4]);
                wu0 = float4(kS2Lut[pu.x] + kS3Hi[hu & 15u]);
                wu1 = float4(kS2Lut[pu.y] + kS3Hi[hu >> 4]);
            }
            #pragma unroll
            for (int i = 0; i < MM; ++i) {
                device const float4* xp = (device const float4*)(x_in + ulong(tk[i]) * 2304ul + uint(sbi * 256 + j));
                const float4 x0 = xp[0], x1 = xp[1];
                ag[i] = fma(effg, dot(wg0, x0) + dot(wg1, x1), ag[i]);
                au[i] = fma(effu, dot(wu0, x0) + dot(wu1, x1), au[i]);
            }
        }
        return;
    }
    // F>3: fall back to the generic loop structure with MM unroll hint
    for (int unit = lane; unit < 288; unit += 32) {
        const int sbi = unit >> 5, u = unit & 31, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
        device const uchar* bg = rg + (size_t)sbi * SB;
        device const uchar* bu = ru + (size_t)sbi * SB;
        const float effg = float(as_type<half>(ld16(bg))) * (float(bg[2 + g]) * (1.0f / 255.0f));
        const float effu = float(as_type<half>(ld16(bu))) * (float(bu[2 + g]) * (1.0f / 255.0f));
        float4 wg0, wg1, wu0, wu1;
        sk_w8<F>(bg + 6, j, wg0, wg1);
        sk_w8<F>(bu + 6, j, wu0, wu1);
        #pragma unroll
        for (int i = 0; i < MM; ++i) {
            device const float4* xp = (device const float4*)(x_in + ulong(tk[i]) * 2304ul + uint(sbi * 256 + j));
            const float4 x0 = xp[0], x1 = xp[1];
            ag[i] = fma(effg, dot(wg0, x0) + dot(wg1, x1), ag[i]);
            au[i] = fma(effu, dot(wu0, x0) + dot(wu1, x1), au[i]);
        }
    }
}

// mm-spec kernel with full-x threadgroup staging: the x activation rows for all
// tokens in this chunk are staged ONCE per expert-rowgroup into threadgroup memory
// (single barrier), then every decode read hits on-chip SRAM instead of the device
// load path. Weights continue streaming from DRAM at full bandwidth.
template <int F, int MM>
static inline void sk_w13_chunk_mm_xstg(
    device const uchar* body, int r, device const float* x_in,
    thread const uint* tk, int lane, thread float* ag, thread float* au,
    threadgroup float* sX, int tid) {
    constexpr int SB = sk_sb_bytes(F);
    const size_t rowb = 9ul * SB;
    device const uchar* gu = body + 2304;
    device const uchar* rg = gu + (size_t)(2 * r) * rowb;
    device const uchar* ru = gu + (size_t)(2 * r + 1) * rowb;
    if (F == 2 || F == 3) {
        const int u = lane, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
        for (int unit = lane; unit < 288; unit += 32) {
            const int sbi = unit >> 5;
            device const uchar* bg = rg + (size_t)sbi * SB;
            device const uchar* bu = ru + (size_t)sbi * SB;
            const float effg = float(as_type<half>(ld16(bg))) * (float(bg[2 + g]) * (1.0f / 255.0f));
            const float effu = float(as_type<half>(ld16(bu))) * (float(bu[2 + g]) * (1.0f / 255.0f));
            device const uchar* bgp = bg + 6;
            device const uchar* bup = bu + 6;
            const uchar2 pg = uchar2(bgp[j >> 2], bgp[(j >> 2) + 1]);
            const uchar2 pu = uchar2(bup[j >> 2], bup[(j >> 2) + 1]);
            uint hg = 0, hu = 0;
            if (F == 3) {
                hg = uint((bgp + 64)[j >> 3]);
                hu = uint((bup + 64)[j >> 3]);
            }
            float4 wg0, wg1, wu0, wu1;
            if (F == 2) {
                wg0 = float4(kS2Lut[pg.x]);
                wg1 = float4(kS2Lut[pg.y]);
                wu0 = float4(kS2Lut[pu.x]);
                wu1 = float4(kS2Lut[pu.y]);
            } else {
                wg0 = float4(kS2Lut[pg.x] + kS3Hi[hg & 15u]);
                wg1 = float4(kS2Lut[pg.y] + kS3Hi[hg >> 4]);
                wu0 = float4(kS2Lut[pu.x] + kS3Hi[hu & 15u]);
                wu1 = float4(kS2Lut[pu.y] + kS3Hi[hu >> 4]);
            }
            #pragma unroll
            for (int i = 0; i < MM; ++i) {
                threadgroup const float4* xp = (threadgroup const float4*)(sX + i * 2304 + uint(sbi * 256 + j));
                const float4 x0 = xp[0], x1 = xp[1];
                ag[i] = fma(effg, dot(wg0, x0) + dot(wg1, x1), ag[i]);
                au[i] = fma(effu, dot(wu0, x0) + dot(wu1, x1), au[i]);
            }
        }
        return;
    }
    // F>3 fallback: same as mm variant without staging
    for (int unit = lane; unit < 288; unit += 32) {
        const int sbi = unit >> 5, u = unit & 31, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
        device const uchar* bg = rg + (size_t)sbi * SB;
        device const uchar* bu = ru + (size_t)sbi * SB;
        const float effg = float(as_type<half>(ld16(bg))) * (float(bg[2 + g]) * (1.0f / 255.0f));
        const float effu = float(as_type<half>(ld16(bu))) * (float(bu[2 + g]) * (1.0f / 255.0f));
        float4 wg0, wg1, wu0, wu1;
        sk_w8<F>(bg + 6, j, wg0, wg1);
        sk_w8<F>(bu + 6, j, wu0, wu1);
        #pragma unroll
        for (int i = 0; i < MM; ++i) {
            device const float4* xp = (device const float4*)(x_in + ulong(tk[i]) * 2304ul + uint(sbi * 256 + j));
            const float4 x0 = xp[0], x1 = xp[1];
            ag[i] = fma(effg, dot(wg0, x0) + dot(wg1, x1), ag[i]);
            au[i] = fma(effu, dot(wu0, x0) + dot(wu1, x1), au[i]);
        }
    }
}

// x-staged variant of ink_moe_gu_sk23_mm
kernel void ink_moe_gu_sk23_mm_xstg(
    device const uchar* sec4        [[buffer(0)]],
    device const InkExpertDev* ex   [[buffer(1)]],
    device const float* x_in        [[buffer(2)]],
    device const int* uexp          [[buffer(3)]],
    device const int* uoff          [[buffer(4)]],
    device const int* ucnt          [[buffer(5)]],
    device const int* pair_list     [[buffer(6)]],
    device const uint* meta         [[buffer(7)]],
    device float* h_act             [[buffer(8)]],
    device const uchar* sec4_1      [[buffer(9)]],
    device const uchar* sec4_2      [[buffer(10)]],
    device const uchar* sec4_3      [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int y = int(tgp.y);
    if (y >= int(meta[0])) return;
    const uint sg = tid >> 5, lane = tid & 31;
    const int r = int(tgp.x) * 8 + int(sg);
    if (r >= 1152) return;
    const int e = uexp[y], off = uoff[y], n = ucnt[y];
    const InkExpertDev ed = ex[e];
    device const uchar* body = ink_sec4_ptr(ed.chunk_idx, sec4, sec4_1, sec4_2, sec4_3) + ed.body_off;
    const bool is_sk_dn = (ed.dn_code != 15 && ed.dn_code != 16 && ed.dn_code != 20);
    const float inv_sq = is_sk_dn ? (1.0f / float(as_type<half>(ld16(body + 2 * r)))) : 1.0f;

    if (n == 1) {
        const uint pid0 = uint(pair_list[off]), tk0 = pid0 >> 3u;
        float ag0 = 0.0f, au0 = 0.0f;
        if (ed.gu_code == 3)      sk_w13_chunk_mm<3, 1>(body, r, x_in, &tk0, int(lane), &ag0, &au0);
        else if (ed.gu_code == 2) sk_w13_chunk_mm<2, 1>(body, r, x_in, &tk0, int(lane), &ag0, &au0);
        else                      sf4_w13_chunk_s<32>(body, r, x_in, &tk0, 1, int(lane), &ag0, &au0);
        const float g2 = simd_sum(ag0), u2 = simd_sum(au0);
        if (lane == 0) h_act[ulong(pid0) * 1152ul + uint(r)] = situ_act(g2, u2) * inv_sq;
        return;
    }
    threadgroup float sX[2 * 2304];
    for (int t0 = 0; t0 < n; t0 += 2) {
        const int mm = min(2, n - t0);
        uint pid[8], tk[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) if (i < mm) { pid[i] = uint(pair_list[off + t0 + i]); tk[i] = pid[i] >> 3u; }
        // Stage all tokens' x rows cooperatively in ONE pass (one barrier per chunk)
        {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i >= mm) break;
                device const float* xs = x_in + ulong(tk[i]) * 2304ul;
                for (int cidx = int(tid); cidx < 2304; cidx += 256) sX[i * 2304 + cidx] = xs[cidx];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float ag[8] = {0,0,0,0,0,0,0,0}, au[8] = {0,0,0,0,0,0,0,0};
        const bool sk3 = (ed.gu_code == 3), sk2 = (ed.gu_code == 2);
        switch (mm) {
        case 8:
            if (sk3)      sk_w13_chunk_mm_xstg<3, 8>(body, r, x_in, tk, int(lane), ag, au, sX, int(tid));
            else if (sk2) sk_w13_chunk_mm_xstg<2, 8>(body, r, x_in, tk, int(lane), ag, au, sX, int(tid));
            else          sf4_w13_chunk_s<32>(body, r, x_in, tk, mm, int(lane), ag, au);
            break;
        case 7:
            if (sk3)      sk_w13_chunk_mm_xstg<3, 7>(body, r, x_in, tk, int(lane), ag, au, sX, int(tid));
            else if (sk2) sk_w13_chunk_mm_xstg<2, 7>(body, r, x_in, tk, int(lane), ag, au, sX, int(tid));
            else          sf4_w13_chunk_s<32>(body, r, x_in, tk, mm, int(lane), ag, au);
            break;
        case 6:
            if (sk3)      sk_w13_chunk_mm_xstg<3, 6>(body, r, x_in, tk, int(lane), ag, au, sX, int(tid));
            else if (sk2) sk_w13_chunk_mm_xstg<2, 6>(body, r, x_in, tk, int(lane), ag, au, sX, int(tid));
            else          sf4_w13_chunk_s<32>(body, r, x_in, tk, mm, int(lane), ag, au);
            break;
        case 5:
            if (sk3)      sk_w13_chunk_mm_xstg<3, 5>(body, r, x_in, tk, int(lane), ag, au, sX, int(tid));
            else if (sk2) sk_w13_chunk_mm_xstg<2, 5>(body, r, x_in, tk, int(lane), ag, au, sX, int(tid));
            else          sf4_w13_chunk_s<32>(body, r, x_in, tk, mm, int(lane), ag, au);
            break;
        case 4:
            if (sk3)      sk_w13_chunk_mm_xstg<3, 4>(body, r, x_in, tk, int(lane), ag, au, sX, int(tid));
            else if (sk2) sk_w13_chunk_mm_xstg<2, 4>(body, r, x_in, tk, int(lane), ag, au, sX, int(tid));
            else          sf4_w13_chunk_s<32>(body, r, x_in, tk, mm, int(lane), ag, au);
            break;
        case 3:
            if (sk3)      sk_w13_chunk_mm_xstg<3, 3>(body, r, x_in, tk, int(lane), ag, au, sX, int(tid));
            else if (sk2) sk_w13_chunk_mm_xstg<2, 3>(body, r, x_in, tk, int(lane), ag, au, sX, int(tid));
            else          sf4_w13_chunk_s<32>(body, r, x_in, tk, mm, int(lane), ag, au);
            break;
        case 2:
            if (sk3)      sk_w13_chunk_mm_xstg<3, 2>(body, r, x_in, tk, int(lane), ag, au, sX, int(tid));
            else if (sk2) sk_w13_chunk_mm_xstg<2, 2>(body, r, x_in, tk, int(lane), ag, au, sX, int(tid));
            else          sf4_w13_chunk_s<32>(body, r, x_in, tk, mm, int(lane), ag, au);
            break;
        default:
            if (sk3)      sk_w13_chunk_mm_xstg<3, 1>(body, r, x_in, tk, int(lane), ag, au, sX, int(tid));
            else if (sk2) sk_w13_chunk_mm_xstg<2, 1>(body, r, x_in, tk, int(lane), ag, au, sX, int(tid));
            else          sf4_w13_chunk_s<32>(body, r, x_in, tk, mm, int(lane), ag, au);
            break;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = 0; i < mm; ++i) {
            const float g2 = simd_sum(ag[i]), u2 = simd_sum(au[i]);
            if (lane == 0) h_act[ulong(pid[i]) * 1152ul + uint(r)] = situ_act(g2, u2) * inv_sq;
        }
    }
}

// mm-specialized kernel variant of ink_moe_gu_sk23 (chunk loop unrolled, registers pinned)
// tile body shared by the standalone kernel and the fused gu+dn worker: y = expert slot (uexp index),
// tx = tile column (tgp.x equivalent), tid = thread index inside the 256-thread group.
static inline void ink_moe_gu_sk23_tile(
    device const uchar* sec4,
    device const InkExpertDev* ex,
    device const float* x_in,
    device const int* uexp,
    device const int* uoff,
    device const int* ucnt,
    device const int* pair_list,
    device const uint* meta,
    device float* h_act,
    device const uchar* sec4_1,
    device const uchar* sec4_2,
    device const uchar* sec4_3,
    const int y, const int tx, const uint tid) {
    if (y >= int(meta[0])) return;
    const uint sg = tid >> 5, lane = tid & 31;
    const int r = tx * 8 + int(sg);
    if (r >= 1152) return;
    const int e = uexp[y], off = uoff[y], n = ucnt[y];
    const InkExpertDev ed = ex[e];
    device const uchar* body = ink_sec4_ptr(ed.chunk_idx, sec4, sec4_1, sec4_2, sec4_3) + ed.body_off;
    const bool is_sk_dn = (ed.dn_code != 15 && ed.dn_code != 16 && ed.dn_code != 20);
    const float inv_sq = is_sk_dn ? (1.0f / float(as_type<half>(ld16(body + 2 * r)))) : 1.0f;

    if (n == 1) {
        const uint pid0 = uint(pair_list[off]), tk0 = pid0 >> 3u;
        float ag0 = 0.0f, au0 = 0.0f;
        if (ed.gu_code == 3)      sk_w13_chunk_mm<3, 1>(body, r, x_in, &tk0, int(lane), &ag0, &au0);
        else if (ed.gu_code == 2) sk_w13_chunk_mm<2, 1>(body, r, x_in, &tk0, int(lane), &ag0, &au0);
        else                      sf4_w13_chunk_s<32>(body, r, x_in, &tk0, 1, int(lane), &ag0, &au0);
        const float g2 = simd_sum(ag0), u2 = simd_sum(au0);
        if (lane == 0) h_act[ulong(pid0) * 1152ul + uint(r)] = situ_act(g2, u2) * inv_sq;
        return;
    }
    for (int t0 = 0; t0 < n; t0 += 8) {
        const int mm = min(8, n - t0);
        uint pid[8], tk[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) if (i < mm) { pid[i] = uint(pair_list[off + t0 + i]); tk[i] = pid[i] >> 3u; }
        float ag[8] = {0,0,0,0,0,0,0,0}, au[8] = {0,0,0,0,0,0,0,0};
        const bool sk3 = (ed.gu_code == 3), sk2 = (ed.gu_code == 2);
        switch (mm) {
        case 8:
            if (sk3)      sk_w13_chunk_mm<3, 8>(body, r, x_in, tk, int(lane), ag, au);
            else if (sk2) sk_w13_chunk_mm<2, 8>(body, r, x_in, tk, int(lane), ag, au);
            else          sf4_w13_chunk_s<32>(body, r, x_in, tk, mm, int(lane), ag, au);
            break;
        case 7:
            if (sk3)      sk_w13_chunk_mm<3, 7>(body, r, x_in, tk, int(lane), ag, au);
            else if (sk2) sk_w13_chunk_mm<2, 7>(body, r, x_in, tk, int(lane), ag, au);
            else          sf4_w13_chunk_s<32>(body, r, x_in, tk, mm, int(lane), ag, au);
            break;
        case 6:
            if (sk3)      sk_w13_chunk_mm<3, 6>(body, r, x_in, tk, int(lane), ag, au);
            else if (sk2) sk_w13_chunk_mm<2, 6>(body, r, x_in, tk, int(lane), ag, au);
            else          sf4_w13_chunk_s<32>(body, r, x_in, tk, mm, int(lane), ag, au);
            break;
        case 5:
            if (sk3)      sk_w13_chunk_mm<3, 5>(body, r, x_in, tk, int(lane), ag, au);
            else if (sk2) sk_w13_chunk_mm<2, 5>(body, r, x_in, tk, int(lane), ag, au);
            else          sf4_w13_chunk_s<32>(body, r, x_in, tk, mm, int(lane), ag, au);
            break;
        case 4:
            if (sk3)      sk_w13_chunk_mm<3, 4>(body, r, x_in, tk, int(lane), ag, au);
            else if (sk2) sk_w13_chunk_mm<2, 4>(body, r, x_in, tk, int(lane), ag, au);
            else          sf4_w13_chunk_s<32>(body, r, x_in, tk, mm, int(lane), ag, au);
            break;
        case 3:
            if (sk3)      sk_w13_chunk_mm<3, 3>(body, r, x_in, tk, int(lane), ag, au);
            else if (sk2) sk_w13_chunk_mm<2, 3>(body, r, x_in, tk, int(lane), ag, au);
            else          sf4_w13_chunk_s<32>(body, r, x_in, tk, mm, int(lane), ag, au);
            break;
        case 2:
            if (sk3)      sk_w13_chunk_mm<3, 2>(body, r, x_in, tk, int(lane), ag, au);
            else if (sk2) sk_w13_chunk_mm<2, 2>(body, r, x_in, tk, int(lane), ag, au);
            else          sf4_w13_chunk_s<32>(body, r, x_in, tk, mm, int(lane), ag, au);
            break;
        default:
            if (sk3)      sk_w13_chunk_mm<3, 1>(body, r, x_in, tk, int(lane), ag, au);
            else if (sk2) sk_w13_chunk_mm<2, 1>(body, r, x_in, tk, int(lane), ag, au);
            else          sf4_w13_chunk_s<32>(body, r, x_in, tk, mm, int(lane), ag, au);
            break;
        }
        for (int i = 0; i < mm; ++i) {
            const float g2 = simd_sum(ag[i]), u2 = simd_sum(au[i]);
            if (lane == 0) h_act[ulong(pid[i]) * 1152ul + uint(r)] = situ_act(g2, u2) * inv_sq;
        }
    }
}

kernel void ink_moe_gu_sk23_mm(
    device const uchar* sec4        [[buffer(0)]],
    device const InkExpertDev* ex   [[buffer(1)]],
    device const float* x_in        [[buffer(2)]],
    device const int* uexp          [[buffer(3)]],
    device const int* uoff          [[buffer(4)]],
    device const int* ucnt          [[buffer(5)]],
    device const int* pair_list     [[buffer(6)]],
    device const uint* meta         [[buffer(7)]],
    device float* h_act             [[buffer(8)]],
    device const uchar* sec4_1      [[buffer(9)]],
    device const uchar* sec4_2      [[buffer(10)]],
    device const uchar* sec4_3      [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    ink_moe_gu_sk23_tile(sec4, ex, x_in, uexp, uoff, ucnt, pair_list, meta, h_act,
                       sec4_1, sec4_2, sec4_3, int(tgp.y), int(tgp.x), tid);
}

// INK_MOE_SPARSE column-GEMV escape for the M <= 2 decode/verify plane.
//
// Shape: 128 threads own 128 adjacent intermediate output columns. There is no
// threadgroup stage, no barrier and no simd reduction inside a K part; one
// thread decodes its column's gate/up rows in registers and forms the fp32 dot
// chain itself. tgp.x = tile_x * 2 + part splits the expert's K=2304 into two
// contiguous scale-group halves (groups 0..17 / 18..35), the Apple7 column-tile
// MOE_MMA_SPLIT=2 geometry transplanted onto SQ-10 sk2/sk3 rows.
//
// Numerics contract (rows-unified sparse plane): the runner dispatches this
// kernel for M=1 decode AND for verify rows whenever the sparse gate is active;
// M <= 2 plus unique top-k experts per row structurally bounds every expert tile
// at two live rows. Row 0 and row 1 each accumulate in one independent chain
// whose operation order does not depend on whether the other row exists, so the
// same logical row follows one chain across M=1/M=2 within this opt-in plane.
// The guard below returns for n > 2: that state is outside the M <= 2 contract,
// and falling back inside the same dispatch would silently mix summation planes.
// These bits are intentionally NOT the production GEMV bits (different column-vs-
// lane ownership and split reduce); like INK_MOE_MMA this is a self-consistent
// experimental numerics plane, default OFF.
template <int F>
static inline void ink_moe_sparse_column_accum(
    device const uchar* gu,
    const size_t rowb,
    const int outcol,
    device const float* x_in,
    const uint tk0,
    const uint tk1,
    const bool row1,
    const int g_begin,
    thread float& ag0,
    thread float& au0,
    thread float& ag1,
    thread float& au1) {
    constexpr int SB = sk_sb_bytes(F);
    device const uchar* rg = gu + (size_t)(2 * outcol) * rowb;
    device const uchar* ru = gu + (size_t)(2 * outcol + 1) * rowb;
    for (int grp = g_begin; grp < g_begin + 18; ++grp) {
        const int sbi = grp >> 2;
        const int gg = grp & 3;
        device const uchar* bg = rg + (size_t)sbi * SB;
        device const uchar* bu = ru + (size_t)sbi * SB;
        const float effg = float(as_type<half>(ld16(bg))) * (float(bg[2 + gg]) * (1.0f / 255.0f));
        const float effu = float(as_type<half>(ld16(bu))) * (float(bu[2 + gg]) * (1.0f / 255.0f));
        device const uchar* bgp = bg + 6;
        device const uchar* bup = bu + 6;
        device const float* x0base = x_in + ulong(tk0) * 2304ul;
        device const float* x1base = x_in + ulong(tk1) * 2304ul;
        float sg0 = 0.0f, su0 = 0.0f, sg1 = 0.0f, su1 = 0.0f;
        #pragma unroll
        for (int cc = 0; cc < 8; ++cc) {
            const int col = (grp << 6) + (cc << 3);
            float4 wg0, wg1, wu0, wu1;
            sk_w8<F>(bgp, col & 255, wg0, wg1);
            sk_w8<F>(bup, col & 255, wu0, wu1);
            device const float4* x0p = (device const float4*)(x0base + uint(col));
            const float4 x00 = x0p[0], x01 = x0p[1];
            sg0 += dot(wg0, x00) + dot(wg1, x01);
            su0 += dot(wu0, x00) + dot(wu1, x01);
            if (row1) {
                device const float4* x1p = (device const float4*)(x1base + uint(col));
                const float4 x10 = x1p[0], x11 = x1p[1];
                sg1 += dot(wg0, x10) + dot(wg1, x11);
                su1 += dot(wu0, x10) + dot(wu1, x11);
            }
        }
        ag0 = fma(effg, sg0, ag0);
        au0 = fma(effu, su0, au0);
        if (row1) {
            ag1 = fma(effg, sg1, ag1);
            au1 = fma(effu, su1, au1);
        }
    }
}

kernel void ink_moe_gu_sk23_sparse(
    device const uchar* sec4        [[buffer(0)]],
    device const InkExpertDev* ex   [[buffer(1)]],
    device const float* x_in        [[buffer(2)]],
    device const int* uexp          [[buffer(3)]],
    device const int* uoff          [[buffer(4)]],
    device const int* ucnt          [[buffer(5)]],
    device const int* pair_list     [[buffer(6)]],
    device const uint* meta         [[buffer(7)]],
    device float* h_sparse          [[buffer(8)]],   // [part][P][1152][gate,up] partial sums
    device const uchar* sec4_1      [[buffer(9)]],
    device const uchar* sec4_2      [[buffer(10)]],
    device const uchar* sec4_3      [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int y = int(tgp.y);
    if (y >= int(meta[0])) return;
    const int part = int(tgp.x) & 1;
    const int outcol = (int(tgp.x) >> 1) * 128 + int(tid);
    const int e = uexp[y], off = uoff[y], n = ucnt[y];
    if (n <= 0) return;
    const InkExpertDev ed = ex[e];
    if (ed.gu_code != 2 && ed.gu_code != 3) return;
    const int F = int(ed.gu_code);
    const size_t rowb = 9ul * (size_t)sk_sb_bytes(F);
    device const uchar* body = ink_sec4_ptr(ed.chunk_idx, sec4, sec4_1, sec4_2, sec4_3) + ed.body_off;
    device const uchar* gu = body + 2304;
    const int g_begin = part * 18;
    const uint cap = uint(meta[26]);

    // Rows-unified sparse plane across ALL batch widths: every row's chain is
    // pair-position-independent (see docs/inkling-optimization/sparse-column-numerics.md).
    // Pairs advance two rows per weight pass; row bits never depend on pairing because
    // no arithmetic crosses rows. n > 2 pays weight re-reads (G2 perf note) but stays
    // inside the SAME numerics plane — the M-width gate that used to live here mixed
    // planes by batch width and broke verify/decode byte identity.
    for (int base = 0; base < n; base += 2) {
        const uint pid0 = uint(pair_list[off + base]);
        const uint pid1 = (base + 1 < n) ? uint(pair_list[off + base + 1]) : 0u;
        const uint tk0 = pid0 >> 3u, tk1 = pid1 >> 3u;
        const bool row1 = (base + 1 < n);
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        if (F == 3) {
            ink_moe_sparse_column_accum<3>(gu, rowb, outcol, x_in, tk0, tk1, row1, g_begin, ag0, au0, ag1, au1);
        } else {
            ink_moe_sparse_column_accum<2>(gu, rowb, outcol, x_in, tk0, tk1, row1, g_begin, ag0, au0, ag1, au1);
        }
        device float2* dst0 = (device float2*)(h_sparse + (((size_t)part * cap + (size_t)pid0) * 2304ul + (size_t)outcol * 2ul));
        *dst0 = float2(ag0, au0);
        if (row1) {
            device float2* dst1 = (device float2*)(h_sparse + (((size_t)part * cap + (size_t)pid1) * 2304ul + (size_t)outcol * 2ul));
            *dst1 = float2(ag1, au1);
        }
    }
}

// Fixed-order merge of the two sparse K parts. part0 + part1 is a single fp32 add
// with a statically fixed operand order; SITU and the sk-dn row scale then close
// in the same per-element plane for M=1 and verify rows. No atomics and no spin:
// the dispatch barrier between the two kernels is the synchronization.
kernel void ink_moe_gu_sk23_sparse_reduce(
    device const uchar* sec4        [[buffer(0)]],
    device const InkExpertDev* ex   [[buffer(1)]],
    device const int* uexp          [[buffer(3)]],
    device const int* uoff          [[buffer(4)]],
    device const int* ucnt          [[buffer(5)]],
    device const int* pair_list     [[buffer(6)]],
    device const uint* meta         [[buffer(7)]],
    device const float* h_sparse    [[buffer(8)]],
    device float* h_act             [[buffer(9)]],
    device const uchar* sec4_1      [[buffer(10)]],
    device const uchar* sec4_2      [[buffer(11)]],
    device const uchar* sec4_3      [[buffer(12)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int y = int(tgp.y);
    if (y >= int(meta[0])) return;
    const int outcol = int(tgp.x) * 128 + int(tid);
    const int e = uexp[y], off = uoff[y], n = ucnt[y];
    if (n <= 0) return;
    const InkExpertDev ed = ex[e];
    device const uchar* body = ink_sec4_ptr(ed.chunk_idx, sec4, sec4_1, sec4_2, sec4_3) + ed.body_off;
    const bool is_sk_dn = (ed.dn_code != 15 && ed.dn_code != 16 && ed.dn_code != 20);
    const float inv_sq = is_sk_dn ? (1.0f / float(as_type<half>(ld16(body + 2 * outcol)))) : 1.0f;
    const size_t part_stride = (size_t)meta[26] * 2304ul;
    for (int i = 0; i < n; ++i) {
        const uint pid = uint(pair_list[off + i]);
        const size_t elem = (size_t)pid * 2304ul + (size_t)outcol * 2ul;
        const float g = h_sparse[elem] + h_sparse[part_stride + elem];
        const float u = h_sparse[elem + 1] + h_sparse[part_stride + elem + 1];
        h_act[ulong(pid) * 1152ul + uint(outcol)] = situ_act(g, u) * inv_sq;
    }
}

// Generic mixed-codec MoE gate/up + SITU (Apple M1/M2 G13/G14 GlobalISel-safe: pure uint indexing, single mm<=4 loop!)
kernel void ink_moe_gu_situ(
    device const uchar* sec4        [[buffer(0)]],
    device const InkExpertDev* ex   [[buffer(1)]],
    device const float* x_in        [[buffer(2)]],
    device const int* uexp          [[buffer(3)]],
    device const int* uoff          [[buffer(4)]],
    device const int* ucnt          [[buffer(5)]],
    device const int* pair_list     [[buffer(6)]],
    device const uint* meta         [[buffer(7)]],
    device float* h_act             [[buffer(8)]],
    device const uchar* sec4_1      [[buffer(9)]],
    device const uchar* sec4_2      [[buffer(10)]],
    device const uchar* sec4_3      [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int y = int(tgp.y);
    if (y >= int(meta[0])) return;
    const uint sg = tid >> 5, lane = tid & 31;
    const int r = int(tgp.x) * 8 + int(sg);
    if (r >= 1152) return;

    const int e = uexp[y], off = uoff[y], n = ucnt[y];
    const InkExpertDev ed = ex[e];
    device const uchar* body = ink_sec4_ptr(ed.chunk_idx, sec4, sec4_1, sec4_2, sec4_3) + ed.body_off;
    const bool is_sk_dn = (ed.dn_code != 15 && ed.dn_code != 16 && ed.dn_code != 20);
    const float inv_sq = is_sk_dn ? (1.0f / float(as_type<half>(ld16(body + 2 * r)))) : 1.0f;

    for (int t0 = 0; t0 < n; t0 += 4) {
        const int mm = min(4, n - t0);
        uint pid[4], tk[4];
        for (int i = 0; i < mm; ++i) {
            const uint p = uint(pair_list[off + t0 + i]);
            pid[i] = p;
            tk[i] = p >> 3u;
        }
        float ag[4] = {0,0,0,0};
        float au[4] = {0,0,0,0};
        if (ed.gu_code == 15)      sf4_w13_chunk_s<32>(body, r, x_in, tk, mm, int(lane), ag, au);
        else if (ed.gu_code == 16) mx8_w13_chunk(body, r, x_in, tk, mm, int(lane), ag, au);
        else if (ed.gu_code == 20) gguf_w13_chunk(body, r, x_in, tk, mm, int(lane), ag, au);
        else if (ed.gu_code == 3)  sk_w13_chunk<3>(body, r, x_in, tk, mm, int(lane), ag, au);
        else if (ed.gu_code == 2)  sk_w13_chunk<2>(body, r, x_in, tk, mm, int(lane), ag, au);
        else if (ed.gu_code == 4)  sk_w13_chunk<4>(body, r, x_in, tk, mm, int(lane), ag, au);
        else if (ed.gu_code == 5)  sk_w13_chunk<5>(body, r, x_in, tk, mm, int(lane), ag, au);
        else if (ed.gu_code == 6)  sk_w13_chunk<6>(body, r, x_in, tk, mm, int(lane), ag, au);
        else if (ed.gu_code == 8)  sk_w13_chunk<8>(body, r, x_in, tk, mm, int(lane), ag, au);

        for (int i = 0; i < mm; ++i) {
            const float g = simd_sum(ag[i]);
            const float u = simd_sum(au[i]);
            if (lane == 0) h_act[ulong(pid[i]) * 1152ul + uint(r)] = situ_act(g, u) * inv_sq;
        }
    }
}

template <int STEP>
static inline void sf4_w2_pair_s(
    device const uchar* body, uint dn_off, int rp, device const float* h_act,
    thread const uint* pid, int mm, int lane, thread float* a0, thread float* a1) {
    device const float* hdr = (device const float*)body;
    const float outer = hdr[2] / hdr[3];
    device const uchar* p_base = body + dn_off;
    device const uchar* s_base = p_base + 1327104;
    const int r0 = 2 * rp, r1 = 2 * rp + 1;
    device const uint2* p0 = (device const uint2*)(p_base + (size_t)r0 * 576);
    device const uchar* s0 = s_base + (size_t)r0 * 72;
    device const uint2* p1 = (device const uint2*)(p_base + (size_t)r1 * 576);
    device const uchar* s1 = s_base + (size_t)r1 * 72;

    for (int b = lane; b < 72; b += STEP) {
        const float sc0 = e4m3_to_f32(s0[b]) * outer;
        const float sc1 = e4m3_to_f32(s1[b]) * outer;
        const uint2 b0 = p0[b], b1 = p1[b];
        const float4 w00 = float4(kE2M1[b0.x & 15u], kE2M1[(b0.x >> 4) & 15u], kE2M1[(b0.x >> 8) & 15u], kE2M1[(b0.x >> 12) & 15u]);
        const float4 w01 = float4(kE2M1[(b0.x >> 16) & 15u], kE2M1[(b0.x >> 20) & 15u], kE2M1[(b0.x >> 24) & 15u], kE2M1[b0.x >> 28]);
        const float4 w02 = float4(kE2M1[b0.y & 15u], kE2M1[(b0.y >> 4) & 15u], kE2M1[(b0.y >> 8) & 15u], kE2M1[(b0.y >> 12) & 15u]);
        const float4 w03 = float4(kE2M1[(b0.y >> 16) & 15u], kE2M1[(b0.y >> 20) & 15u], kE2M1[(b0.y >> 24) & 15u], kE2M1[b0.y >> 28]);
        const float4 w10 = float4(kE2M1[b1.x & 15u], kE2M1[(b1.x >> 4) & 15u], kE2M1[(b1.x >> 8) & 15u], kE2M1[(b1.x >> 12) & 15u]);
        const float4 w11 = float4(kE2M1[(b1.x >> 16) & 15u], kE2M1[(b1.x >> 20) & 15u], kE2M1[(b1.x >> 24) & 15u], kE2M1[b1.x >> 28]);
        const float4 w12 = float4(kE2M1[b1.y & 15u], kE2M1[(b1.y >> 4) & 15u], kE2M1[(b1.y >> 8) & 15u], kE2M1[(b1.y >> 12) & 15u]);
        const float4 w13 = float4(kE2M1[(b1.y >> 16) & 15u], kE2M1[(b1.y >> 20) & 15u], kE2M1[(b1.y >> 24) & 15u], kE2M1[b1.y >> 28]);
        for (int i = 0; i < mm; ++i) {
            device const float4* xp = (device const float4*)(h_act + ulong(pid[i]) * 1152ul + uint(b * 16));
            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            a0[i] = fma(sc0, dot(w00, x0) + dot(w01, x1) + dot(w02, x2) + dot(w03, x3), a0[i]);
            a1[i] = fma(sc1, dot(w10, x0) + dot(w11, x1) + dot(w12, x2) + dot(w13, x3), a1[i]);
        }
    }
}

// Vectorized 64-bit uint2 MX8 w2 (144 chunks of 8: STEP=16 -> 9*16 exact iters, ZERO IDLE LANES!)
template <int STEP>
static inline void mx8_w2_pair_s(
    device const uchar* body, uint dn_off, int rp, device const float* h_act,
    thread const uint* pid, int mm, int lane, thread float* a0, thread float* a1) {
    device const uchar* w_base = body + dn_off;
    device const uchar* s_base = w_base + 2654208;
    const int r0 = 2 * rp, r1 = 2 * rp + 1;
    device const uint2* w0 = (device const uint2*)(w_base + (size_t)r0 * 1152);
    device const uchar* s0 = s_base + (size_t)r0 * 36;
    device const uint2* w1 = (device const uint2*)(w_base + (size_t)r1 * 1152);
    device const uchar* s1 = s_base + (size_t)r1 * 36;

    for (int u = lane; u < 144; u += STEP) {
        const int b = u >> 2;
        const float sc0 = ue8m0_to_f32(s0[b]), sc1 = ue8m0_to_f32(s1[b]);
        const uint2 uw = w0[u], vw = w1[u];
        const float4 u0 = float4(e4m3_to_f32(uw.x & 255u), e4m3_to_f32((uw.x >> 8) & 255u), e4m3_to_f32((uw.x >> 16) & 255u), e4m3_to_f32(uw.x >> 24));
        const float4 u1 = float4(e4m3_to_f32(uw.y & 255u), e4m3_to_f32((uw.y >> 8) & 255u), e4m3_to_f32((uw.y >> 16) & 255u), e4m3_to_f32(uw.y >> 24));
        const float4 v0 = float4(e4m3_to_f32(vw.x & 255u), e4m3_to_f32((vw.x >> 8) & 255u), e4m3_to_f32((vw.x >> 16) & 255u), e4m3_to_f32(vw.x >> 24));
        const float4 v1 = float4(e4m3_to_f32(vw.y & 255u), e4m3_to_f32((vw.y >> 8) & 255u), e4m3_to_f32((vw.y >> 16) & 255u), e4m3_to_f32(vw.y >> 24));
        for (int i = 0; i < mm; ++i) {
            device const float4* xp = (device const float4*)(h_act + ulong(pid[i]) * 1152ul + uint(u * 8));
            const float4 x0 = xp[0], x1 = xp[1];
            a0[i] = fma(sc0, dot(u0, x0) + dot(u1, x1), a0[i]);
            a1[i] = fma(sc1, dot(v0, x0) + dot(v1, x1), a1[i]);
        }
    }
}

template <int F>
static inline void sk_w2_paired2(
    device const uchar* body, uint dn_off, int rp, device const float* h_act,
    thread const uint* pid, int mm, int lane, thread float* a0, thread float* a1) {
    constexpr int SB = sk_sb_bytes(F);
    device const uchar* pr = body + dn_off + (size_t)rp * 9ul * SB;
    for (int unit = lane; unit < 288; unit += 32) {
        const int sbi = unit >> 5, u = unit & 31, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
        device const uchar* blk = pr + (size_t)sbi * SB;
        const float eff = float(as_type<half>(ld16(blk))) * (float(blk[2 + g]) * (1.0f / 255.0f));
        float4 w0, w1;
        sk_w8<F>(blk + 6, j, w0, w1);
        const bool is_r1 = (unit >= 144);
        const int col = (is_r1 ? (unit - 144) : unit) << 3;
        for (int i = 0; i < mm; ++i) {
            device const float4* xp = (device const float4*)(h_act + ulong(pid[i]) * 1152ul + uint(col));
            const float val = eff * (dot(w0, xp[0]) + dot(w1, xp[1]));
            if (is_r1) a1[i] += val; else a0[i] += val;
        }
    }
}

// Generic mixed-codec MoE down projection (Apple M1/M2 G13/G14 GlobalISel-safe: pure uint indexing, single mm<=4 loop!)
// Compile-time MM-specialized w2 down-projection decode: unrolled token loop keeps
// accumulators in registers. Structure exactly replicates sk_w2_2pair_coalesced.
template <int F, int MM>
static inline void sk_w2_2pair_coalesced_mm(
    device const uchar* body, uint dn_off, int rp0, device const float* h_act,
    thread const uint* pid, int lane,
    thread float* a0, thread float* a1, thread float* b0, thread float* b1) {
    constexpr int SB = sk_sb_bytes(F);
    const size_t pb = 9ul * (size_t)SB;
    device const uchar* pr0 = body + dn_off + (size_t)rp0 * pb;
    device const uchar* pr1 = pr0 + pb;
    const int g = lane >> 3, j = (g << 6) + ((lane & 7) << 3);

    // Superblocks 0..3 -> 100% row 0 (32-lane contiguous!)
    for (int sbi = 0; sbi < 4; ++sbi) {
        device const uchar* p0 = pr0 + (size_t)sbi * SB;
        device const uchar* p1 = pr1 + (size_t)sbi * SB;
        const float ef0 = float(as_type<half>(ld16(p0))) * (float(p0[2 + g]) * (1.0f / 255.0f));
        const float ef1 = float(as_type<half>(ld16(p1))) * (float(p1[2 + g]) * (1.0f / 255.0f));
        float4 w00, w01, w10, w11;
        sk_w8<F>(p0 + 6, j, w00, w01);
        sk_w8<F>(p1 + 6, j, w10, w11);
        const int col = sbi * 256 + j;
        #pragma unroll
        for (int i = 0; i < MM; ++i) {
            device const float4* xp = (device const float4*)(h_act + ulong(pid[i]) * 1152ul + uint(col));
            const float4 x0 = xp[0], x1 = xp[1];
            a0[i] = fma(ef0, dot(w00, x0) + dot(w01, x1), a0[i]);
            b0[i] = fma(ef1, dot(w10, x0) + dot(w11, x1), b0[i]);
        }
    }
    // Superblock 4 -> split at lane 16 (lanes 0..15 -> row 0 [1024..1151], lanes 16..31 -> row 1 [0..127])
    {
        device const uchar* p0 = pr0 + 4ul * SB;
        device const uchar* p1 = pr1 + 4ul * SB;
        const float ef0 = float(as_type<half>(ld16(p0))) * (float(p0[2 + g]) * (1.0f / 255.0f));
        const float ef1 = float(as_type<half>(ld16(p1))) * (float(p1[2 + g]) * (1.0f / 255.0f));
        float4 w00, w01, w10, w11;
        sk_w8<F>(p0 + 6, j, w00, w01);
        sk_w8<F>(p1 + 6, j, w10, w11);
        const bool is_r1 = (lane >= 16);
        const int col = is_r1 ? ((lane - 16) << 3) : (1024 + (lane << 3));
        #pragma unroll
        for (int i = 0; i < MM; ++i) {
            device const float4* xp = (device const float4*)(h_act + ulong(pid[i]) * 1152ul + uint(col));
            const float4 x0 = xp[0], x1 = xp[1];
            const float v0 = ef0 * (dot(w00, x0) + dot(w01, x1));
            const float v1 = ef1 * (dot(w10, x0) + dot(w11, x1));
            if (is_r1) { a1[i] += v0; b1[i] += v1; }
            else       { a0[i] += v0; b0[i] += v1; }
        }
    }
    // Superblocks 5..8 -> 100% row 1 (32-lane contiguous!)
    for (int sbi = 5; sbi < 9; ++sbi) {
        device const uchar* p0 = pr0 + (size_t)sbi * SB;
        device const uchar* p1 = pr1 + (size_t)sbi * SB;
        const float ef0 = float(as_type<half>(ld16(p0))) * (float(p0[2 + g]) * (1.0f / 255.0f));
        const float ef1 = float(as_type<half>(ld16(p1))) * (float(p1[2 + g]) * (1.0f / 255.0f));
        float4 w00, w01, w10, w11;
        sk_w8<F>(p0 + 6, j, w00, w01);
        sk_w8<F>(p1 + 6, j, w10, w11);
        const int col = (sbi - 5) * 256 + 128 + j;
        #pragma unroll
        for (int i = 0; i < MM; ++i) {
            device const float4* xp = (device const float4*)(h_act + ulong(pid[i]) * 1152ul + uint(col));
            const float4 x0 = xp[0], x1 = xp[1];
            a1[i] = fma(ef0, dot(w00, x0) + dot(w01, x1), a1[i]);
            b1[i] = fma(ef1, dot(w10, x0) + dot(w11, x1), b1[i]);
        }
    }
}

// mm-specialized variant of ink_moe_dn_sk23
// tile body shared by the standalone kernel and the fused gu+dn worker: yy = expert slot,
// tx = tile column (tgp.x equivalent), tid = thread index inside the 256-thread group.
static inline void ink_moe_dn_sk23_tile(
    device const uchar* sec4,
    device const InkExpertDev* ex,
    device const float* topk_w,
    device const int* uexp,
    device const int* uoff,
    device const int* ucnt,
    device const int* pair_list,
    device const uint* meta,
    device const float* h_act,
    device float* y_pairs,
    device const uchar* sec4_1,
    device const uchar* sec4_2,
    device const uchar* sec4_3,
    const int yy, const int tx, const uint tid) {
    if (yy >= int(meta[0])) return;
    const uint sg = tid >> 5, lane = tid & 31;
    const int rp0 = tx * 16 + int(sg) * 2;
    if (rp0 >= 1152) return;

    const int e = uexp[yy], off = uoff[yy], n = ucnt[yy];
    const InkExpertDev ed = ex[e];
    device const uchar* body = ink_sec4_ptr(ed.chunk_idx, sec4, sec4_1, sec4_2, sec4_3) + ed.body_off;

    if (ed.dn_code == 2 || ed.dn_code == 3) {
        if (n == 1) {
            const uint pid0 = uint(pair_list[off]);
            float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
            if (ed.dn_code == 2) sk_w2_2pair_coalesced_mm<2, 1>(body, ed.dn_off, rp0, h_act, &pid0, int(lane), &a0, &a1, &b0, &b1);
            else                 sk_w2_2pair_coalesced_mm<3, 1>(body, ed.dn_off, rp0, h_act, &pid0, int(lane), &a0, &a1, &b0, &b1);
            const float va0 = simd_sum(a0), va1 = simd_sum(a1), vb0 = simd_sum(b0), vb1 = simd_sum(b1);
            if (lane == 0) {
                const float rw = topk_w[pid0];
                device float* dst = y_pairs + ulong(pid0) * 2304ul + uint(2 * rp0);
                dst[0] = va0 * rw; dst[1] = va1 * rw; dst[2] = vb0 * rw; dst[3] = vb1 * rw;
            }
            return;
        }
        for (int t0 = 0; t0 < n; t0 += 2) {
            const int mm = min(2, n - t0);
            uint pid[2];
            for (int i = 0; i < mm; ++i) pid[i] = uint(pair_list[off + t0 + i]);
            float a0[2] = {0,0}, a1[2] = {0,0};
            float b0[2] = {0,0}, b1[2] = {0,0};
            if (mm == 2) {
                if (ed.dn_code == 2) sk_w2_2pair_coalesced_mm<2, 2>(body, ed.dn_off, rp0, h_act, pid, int(lane), a0, a1, b0, b1);
                else                 sk_w2_2pair_coalesced_mm<3, 2>(body, ed.dn_off, rp0, h_act, pid, int(lane), a0, a1, b0, b1);
            } else {
                if (ed.dn_code == 2) sk_w2_2pair_coalesced_mm<2, 1>(body, ed.dn_off, rp0, h_act, pid, int(lane), a0, a1, b0, b1);
                else                 sk_w2_2pair_coalesced_mm<3, 1>(body, ed.dn_off, rp0, h_act, pid, int(lane), a0, a1, b0, b1);
            }
            for (int i = 0; i < mm; ++i) {
                const float va0 = simd_sum(a0[i]), va1 = simd_sum(a1[i]), vb0 = simd_sum(b0[i]), vb1 = simd_sum(b1[i]);
                if (lane == 0) {
                    const float rw = topk_w[pid[i]];
                    device float* dst = y_pairs + ulong(pid[i]) * 2304ul + uint(2 * rp0);
                    dst[0] = va0 * rw; dst[1] = va1 * rw; dst[2] = vb0 * rw; dst[3] = vb1 * rw;
                }
            }
        }
        return;
    }
    // non-sk23 fallthrough: replicate original sf4 path unchanged
    {
        const uint hid = tid >> 4, lane16 = tid & 15u;
        const int rp = tx * 16 + int(hid);
        for (int t0 = 0; t0 < n; t0 += 4) {
            const int mm = min(4, n - t0);
            uint pid[4];
            for (int i = 0; i < mm; ++i) pid[i] = uint(pair_list[off + t0 + i]);
            float a0[4] = {0,0,0,0}, a1[4] = {0,0,0,0};
            sf4_w2_pair_s<16>(body, ed.dn_off, rp, h_act, pid, mm, int(lane16), a0, a1);
            for (int i = 0; i < mm; ++i) {
                const float v0 = moe_sum16(a0[i]), v1 = moe_sum16(a1[i]);
                if (lane16 == 0) {
                    const float rw = topk_w[pid[i]];
                    y_pairs[ulong(pid[i]) * 2304ul + uint(2 * rp)]     = v0 * rw;
                    y_pairs[ulong(pid[i]) * 2304ul + uint(2 * rp + 1)] = v1 * rw;
                }
            }
        }
    }
}

kernel void ink_moe_dn_sk23_mm(
    device const uchar* sec4        [[buffer(0)]],
    device const InkExpertDev* ex   [[buffer(1)]],
    device const float* topk_w      [[buffer(2)]],
    device const int* uexp          [[buffer(3)]],
    device const int* uoff          [[buffer(4)]],
    device const int* ucnt          [[buffer(5)]],
    device const int* pair_list     [[buffer(6)]],
    device const uint* meta         [[buffer(7)]],
    device const float* h_act       [[buffer(8)]],
    device float* y_pairs           [[buffer(9)]],
    device const uchar* sec4_1      [[buffer(10)]],
    device const uchar* sec4_2      [[buffer(11)]],
    device const uchar* sec4_3      [[buffer(12)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    ink_moe_dn_sk23_tile(sec4, ex, topk_w, uexp, uoff, ucnt, pair_list, meta, h_act, y_pairs,
                         sec4_1, sec4_2, sec4_3, int(tgp.y), int(tgp.x), tid);
}

// ============================================================================
// simdgroup-MMA expert GEMM (INK_MOE_MMA=1, verify/decode rows-unified plane)
// Design: docs/inkling-optimization/research/mma-verify-port-design.md
//
// Numerics contract (the whole point of these kernels):
//   * Output element (token row, expert column) is a fixed-ordered chain of
//     simdgroup_multiply_accumulate ops over ascending K. The chain does NOT
//     depend on how many tile rows are live: padding rows are zero-filled and
//     fragments have no cross-row data path, so rows=1 (no-spec decode) and
//     rows=2..8 (verify) produce BIT-IDENTICAL per-row expert outputs.
//   * These bits are NOT the old GEMV bits (different reduction tree + fp16
//     activation quantization). That is by design: the env-gated plane is
//     self-consistent, not bitwise-equal to the default plane.
//   * Weights enter fragments losslessly: sk2/sk3 lattice values are exactly
//     representable fp16; the per-64-column scale (fp16 block scale x byte/255)
//     is applied in fp32 at fixed group boundaries (every 2 K-steps = 64 cols),
//     never folded into the fp16 fragment values.
//   * K-order and group-fold order are compile-time constant loop nests with
//     no data- or shape-dependent branching, so every (row, col) is the same
//     arithmetic regardless of M, expert, or tile position.
//
// sk2/sk3 byte layout (verified against sk_w13_chunk_mm):
//   superblock = 256 input columns: fp16 block scale @0, 4 group bytes @2..5,
//   payload @6. value index pos in [0,256): j = 8*(pos/8), e = pos%8;
//   payload byte pair (j/4, j/4+1) -> kS2Lut lo/hi 4-tuples;
//   sk3 hi byte at payload[64 + j/8], lo nibble for first 4, hi nibble for last 4.
//   group byte g = pos/64, eff = fp32(fp16 scale) * (byte/255) in fp32.
// dn rows are packed two-per-strided-body: output row 2rp covers K 0..575 in
//   superblocks 0..4(first half), row 2rp+1 covers K 576..1151 in the same 9-SB
//   stride (sk_w2_paired2's unit interleave). Global k maps 1:1 to (parity, unit).
// ============================================================================

// Decode the 8 lattice values (no scale) of one 8-wide group into threadgroup half8.
// pos8 = first position of the 8-group within the 256-position superblock.
// Derivation: the original unit mapping j = (g<<6) + ((u&7)<<3) with u = pos/8,
// g = pos/64 collapses to j = pos & ~7 for every pos in [0,256) — i.e. the 8
// consecutive inputs of one group ARE 8 consecutive positions. Byte pair and
// hi-nibble indexing below are exactly sk_w13_chunk_mm's.
template <int F>
static inline void mma_sk_decode8(device const uchar* pay, int pos8, threadgroup half* dst8) {
    const int j = pos8 & ~7;
    const uchar2 p = uchar2(pay[j >> 2], pay[(j >> 2) + 1]);
    uint h = 0;
    if (F == 3) h = uint((pay + 64)[j >> 3]);
    half4 v0, v1;
    if (F == 2) {
        v0 = kS2Lut[p.x];
        v1 = kS2Lut[p.y];
    } else {
        v0 = kS2Lut[p.x] + kS3Hi[h & 15u];
        v1 = kS2Lut[p.y] + kS3Hi[h >> 4];
    }
    dst8[0] = v0.x; dst8[1] = v0.y; dst8[2] = v0.z; dst8[3] = v0.w;
    dst8[4] = v1.x; dst8[5] = v1.y; dst8[6] = v1.z; dst8[7] = v1.w;
}

// fp32 effective scale of the 64-column group covering global k, for one weight row.
// rowbase = start of the row's superblock chain, sb_bytes = codec superblock size.
static inline float mma_sk_eff(device const uchar* rowbase, int sb_bytes, int k) {
    const int sbi = k >> 8, pos = k & 255, g = pos >> 6;
    device const uchar* blk = rowbase + (size_t)sbi * (size_t)sb_bytes;
    return float(as_type<half>(ld16(blk))) * (float(blk[2 + g]) * (1.0f / 255.0f));
}

// Lane map of Apple's simdgroup 8x8 fragment, identical to ink_linear_*_mm8 usage:
// lane covers rows/cols (fm, fn) and holds elements at (fm, fn) and (fm, fn+1)
// in thread_elements()[0/1]. A = activations [rows x 8], B = weights [cols x 8]
// loaded transposed so C = A * B^T lands (row, col) in the fragment.
struct InkMmaLane {
    uint fm;
    uint fn;
};
static inline InkMmaLane ink_mma_lane(uint lane) {
    const uint qid = lane >> 2;
    InkMmaLane l;
    l.fm = (qid & 4u) + ((lane >> 1) & 3u);
    l.fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    return l;
}

// gate/up + SITU MMA tile. grid = (9, n_uniq): each TG = 1 expert x 128 output
// intermediates; each of the 8 simdgroups owns 16 output columns, computing BOTH
// the gate and the up projection for them (2 col-fragments each) so the SITU
// epilogue closes in registers with no cross-simdgroup exchange.
// Weight rows in the SQ-10 sk layout: gate row = 2*outcol, up row = 2*outcol + 1,
// rows chained at gu = body + 2304 with stride 9*SB.
// sW layout per step: 256 weight-rows x 32 halves, row index wr =
//   sg*32 + ((cf<2) ? (cf*8 + c) : (16 + (cf-2)*8 + c)) for column c in [0,8) of
//   that fragment... in practice staging iterates rows directly (see loop).
kernel void ink_moe_gu_sk23_mma(
    device const uchar* sec4        [[buffer(0)]],
    device const InkExpertDev* ex   [[buffer(1)]],
    device const float* x_in        [[buffer(2)]],
    device const int* uexp          [[buffer(3)]],
    device const int* uoff          [[buffer(4)]],
    device const int* ucnt          [[buffer(5)]],
    device const int* pair_list     [[buffer(6)]],
    device const uint* meta         [[buffer(7)]],
    device float* h_act             [[buffer(8)]],
    device const uchar* sec4_1      [[buffer(9)]],
    device const uchar* sec4_2      [[buffer(10)]],
    device const uchar* sec4_3      [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int y = int(tgp.y);
    if (y >= int(meta[0])) return;
    const uint sg = tid >> 5, lane = tid & 31;
    const int e = uexp[y], off = uoff[y], n = ucnt[y];
    const InkExpertDev ed = ex[e];
    if (ed.gu_code != 2 && ed.gu_code != 3) return;   // host gates homogeneous sk layers; mixed layers never dispatch here
    const int F = int(ed.gu_code);
    constexpr int SB3 = 102, SB2 = 70;
    const int SBb = (F == 3) ? SB3 : SB2;
    const size_t rowb = 9ul * (size_t)SBb;
    device const uchar* body = ink_sec4_ptr(ed.chunk_idx, sec4, sec4_1, sec4_2, sec4_3) + ed.body_off;
    device const uchar* gu = body + 2304;
    const bool is_sk_dn = (ed.dn_code != 15 && ed.dn_code != 16 && ed.dn_code != 20);

    const int colbase = int(tgp.x) * 128 + int(sg) * 16;   // this simdgroup's first output column
    const InkMmaLane lm = ink_mma_lane(lane);

    threadgroup half sW[256 * 32];
    threadgroup half sA[16 * 32];
    threadgroup uint s_pid[16];

    for (int t0 = 0; t0 < n; t0 += 16) {
        const int mm = min(16, n - t0);
        if (tid < 16u) {
            s_pid[tid] = (int(tid) < mm) ? uint(pair_list[off + t0 + int(tid)]) : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint my_pid = s_pid[lm.fm < 8 ? lm.fm : lm.fm];  // rows addressed per-fragment below

        // fp32 group-folded totals: [cf 0..3][rf 0..1][element 0..1]; rf indexes the two
        // 8-row fragments (rows 0-7 / 8-15 of this 16-row tile), cf 0,1 = gate col frags,
        // cf 2,3 = up col frags of the SAME output columns as cf 0,1.
        float tot[4][2][2] = {};
        simdgroup_float8x8 acc[4][2];
        for (int cf = 0; cf < 4; ++cf)
            for (int rf = 0; rf < 2; ++rf)
                acc[cf][rf] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (int step = 0; step < 72; ++step) {
            const int k0 = step * 32;
            // ---- stage weights: thread tid owns weight-row wr = tid; rows 0..255 cover
            // 8 sgs x (16 gate rows + 16 up rows). row wr decodes the 32 k of this step.
            {
                const int wr = int(tid);
                const int wsg = wr >> 5, wr_in = wr & 31;
                const bool is_up = wr_in >= 16;
                const int col_in_sg = (wr_in & 15);
                const int outcol = int(tgp.x) * 128 + wsg * 16 + col_in_sg;
                const int wrow = 2 * outcol + (is_up ? 1 : 0);
                device const uchar* rp = gu + (size_t)wrow * rowb;
                threadgroup half* dst = sW + wr * 32;
                for (int kk = 0; kk < 4; ++kk) {
                    const int k = k0 + kk * 8;
                    const int sbi = k >> 8, pos = k & 255;
                    device const uchar* pay = rp + (size_t)sbi * (size_t)SBb + 6;
                    if (F == 3) mma_sk_decode8<3>(pay, pos, dst + kk * 8);
                    else        mma_sk_decode8<2>(pay, pos, dst + kk * 8);
                }
            }
            // ---- stage activations: rows 0..15 x 32 k, zero padding past mm.
            for (int idx = int(tid); idx < 16 * 32; idx += 256) {
                const int r = idx >> 5, c = idx & 31;
                if (r < mm) {
                    const uint pid = s_pid[r], tk = pid >> 3u;
                    sA[idx] = half(x_in[ulong(tk) * 2304ul + uint(k0 + c)]);
                } else {
                    sA[idx] = half(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // ---- 4 fragment steps of 8 k each. B fragments: cf 0/1 gate rows, cf 2/3 up rows,
            // both covering the same 16 output columns in pairs of 8.
            for (int kk = 0; kk < 4; ++kk) {
                simdgroup_half8x8 afrag[2];
                simdgroup_load(afrag[0], sA + 0 * 32 + kk * 8, 32);
                simdgroup_load(afrag[1], sA + 8 * 32 + kk * 8, 32);
                for (int cf = 0; cf < 4; ++cf) {
                    // weight row inside this simdgroup's 32-row block: cf*8 for cf<2 (gate),
                    // 16 + (cf-2)*8 for cf>=2 (up). sW rows are per-thread wr = sg*32 + row.
                    const int wr_base = int(sg) * 32 + ((cf < 2) ? cf * 8 : 16 + (cf - 2) * 8);
                    simdgroup_half8x8 bfrag;
                    simdgroup_load(bfrag, sW + wr_base * 32 + kk * 8, 32, ulong2(0, 0), true);
                    for (int rf = 0; rf < 2; ++rf)
                        simdgroup_multiply_accumulate(acc[cf][rf], afrag[rf], bfrag, acc[cf][rf]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // ---- scale-group fold every 64 columns (2 steps), fp32, fixed order.
            if ((step & 1) == 1) {
                const int kgrp = step * 32 - 32;   // first k of this 64-column group
                for (int cf = 0; cf < 4; ++cf) {
                    const bool is_up = cf >= 2;
                    const int col8 = (cf & 1) * 8;
                    for (int e2 = 0; e2 < 2; ++e2) {
                        const int outcol = colbase + col8 + int(lm.fn) + e2;
                        const int wrow = 2 * outcol + (is_up ? 1 : 0);
                        device const uchar* rp = gu + (size_t)wrow * rowb;
                        const float eff = mma_sk_eff(rp, SBb, kgrp);
                        for (int rf = 0; rf < 2; ++rf) {
                            tot[cf][rf][e2] += eff * acc[cf][rf].thread_elements()[e2];
                            acc[cf][rf] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                        }
                    }
                }
            }
        }
        // ---- epilogue: SITU(gate, up) * inv_sq, fp32, per element. Row of fragment rf is
        // tile row 8*rf + fm; the fragment's row dim is the ACTIVATION row (A matrix rows).
        for (int rf = 0; rf < 2; ++rf) {
            const int row = 8 * rf + int(lm.fm);
            if (row < mm) {
                const uint pid = s_pid[row];
                for (int e2 = 0; e2 < 2; ++e2) {
                    // cf 0,1 gate cols fn+col8*; cf 2,3 same output cols in up rows.
                    const int outcol0 = colbase + int(lm.fn) + e2;
                    const int outcol1 = colbase + 8 + int(lm.fn) + e2;
                    const float g0 = tot[0][rf][e2], g1 = tot[1][rf][e2];
                    const float u0 = tot[2][rf][e2], u1 = tot[3][rf][e2];
                    if (outcol0 < 1152) {
                        float hv = situ_act(g0, u0);
                        if (is_sk_dn) hv *= (1.0f / float(as_type<half>(ld16(body + 2 * outcol0))));
                        h_act[ulong(pid) * 1152ul + uint(outcol0)] = hv;
                    }
                    if (outcol1 < 1152) {
                        float hv = situ_act(g1, u1);
                        if (is_sk_dn) hv *= (1.0f / float(as_type<half>(ld16(body + 2 * outcol1))));
                        h_act[ulong(pid) * 1152ul + uint(outcol1)] = hv;
                    }
                }
            }
        }
        (void)my_pid;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// down-projection MMA tile. grid = (9, n_uniq): each TG = 1 expert x 256 output
// columns (8 sgs x 32), K = 1152 = 36 steps. sk dn codec rows are the paired
// interleave: output row r covers K half r%2; global k maps to unit =
// (r%2)*144 + k/8 within the row's 9-superblock stride. Scale groups every
// 64 columns = 2 steps, same fp32 fold protocol as the gu kernel.
kernel void ink_moe_dn_sk23_mma(
    device const uchar* sec4        [[buffer(0)]],
    device const InkExpertDev* ex   [[buffer(1)]],
    device const float* topk_w      [[buffer(2)]],
    device const int* uexp          [[buffer(3)]],
    device const int* uoff          [[buffer(4)]],
    device const int* ucnt          [[buffer(5)]],
    device const int* pair_list     [[buffer(6)]],
    device const uint* meta         [[buffer(7)]],
    device const float* h_act       [[buffer(8)]],
    device float* y_pairs           [[buffer(9)]],
    device const uchar* sec4_1      [[buffer(10)]],
    device const uchar* sec4_2      [[buffer(11)]],
    device const uchar* sec4_3      [[buffer(12)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int y = int(tgp.y);
    if (y >= int(meta[0])) return;
    const uint sg = tid >> 5, lane = tid & 31;
    const int e = uexp[y], off = uoff[y], n = ucnt[y];
    const InkExpertDev ed = ex[e];
    if (ed.dn_code != 2 && ed.dn_code != 3) return;   // homogeneous-layer gate on host
    const int F = int(ed.dn_code);
    const int SBb = (F == 3) ? 102 : 70;
    const size_t rowstride = 9ul * (size_t)SBb;
    device const uchar* body = ink_sec4_ptr(ed.chunk_idx, sec4, sec4_1, sec4_2, sec4_3) + ed.body_off;
    device const uchar* dn = body + ed.dn_off;

    const int colbase = int(tgp.x) * 256 + int(sg) * 32;
    const InkMmaLane lm = ink_mma_lane(lane);

    threadgroup half sW[256 * 32];
    threadgroup half sA[16 * 32];
    threadgroup uint s_pid[16];

    for (int t0 = 0; t0 < n; t0 += 16) {
        const int mm = min(16, n - t0);
        if (tid < 16u) {
            s_pid[tid] = (int(tid) < mm) ? uint(pair_list[off + t0 + int(tid)]) : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tot[4][2][2] = {};
        simdgroup_float8x8 acc[4][2];
        for (int cf = 0; cf < 4; ++cf)
            for (int rf = 0; rf < 2; ++rf)
                acc[cf][rf] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (int step = 0; step < 36; ++step) {
            const int k0 = step * 32;
            {
                // thread tid owns output column colbase_chunk = (tid/32)*32 chunk rows...
                // 256 threads cover 256 output columns of this TG in column order:
                // wr = tid is the LOCAL output column (0..255), its weight row in the
                // paired layout and unit mapping derived below.
                const int wr = int(tid);
                const int outcol = int(tgp.x) * 256 + wr;
                const int rp = outcol >> 1;             // pair index
                const int parity = outcol & 1;
                device const uchar* pr = dn + (size_t)rp * rowstride;
                threadgroup half* dst = sW + wr * 32;
                for (int kk = 0; kk < 4; ++kk) {
                    const int k = k0 + kk * 8;
                    const int unit = parity * 144 + (k >> 3);
                    const int sbi = unit >> 5, u = unit & 31;
                    const int pos = (u << 3);           // 8-group start within superblock
                    device const uchar* pay = pr + (size_t)sbi * (size_t)SBb + 6;
                    if (F == 3) mma_sk_decode8<3>(pay, pos, dst + kk * 8);
                    else        mma_sk_decode8<2>(pay, pos, dst + kk * 8);
                }
            }
            for (int idx = int(tid); idx < 16 * 32; idx += 256) {
                const int r = idx >> 5, c = idx & 31;
                if (r < mm) {
                    const uint pid = s_pid[r];
                    sA[idx] = half(h_act[ulong(pid) * 1152ul + uint(k0 + c)]);
                } else {
                    sA[idx] = half(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int kk = 0; kk < 4; ++kk) {
                simdgroup_half8x8 afrag[2];
                simdgroup_load(afrag[0], sA + 0 * 32 + kk * 8, 32);
                simdgroup_load(afrag[1], sA + 8 * 32 + kk * 8, 32);
                for (int cf = 0; cf < 4; ++cf) {
                    const int wr_base = int(sg) * 32 + cf * 8;
                    simdgroup_half8x8 bfrag;
                    simdgroup_load(bfrag, sW + wr_base * 32 + kk * 8, 32, ulong2(0, 0), true);
                    for (int rf = 0; rf < 2; ++rf)
                        simdgroup_multiply_accumulate(acc[cf][rf], afrag[rf], bfrag, acc[cf][rf]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((step & 1) == 1) {
                const int kgrp = step * 32 - 32;
                for (int cf = 0; cf < 4; ++cf) {
                    for (int e2 = 0; e2 < 2; ++e2) {
                        const int outcol = colbase + cf * 8 + int(lm.fn) + e2;
                        const int rp = outcol >> 1;
                        const int parity = outcol & 1;
                        device const uchar* pr = dn + (size_t)rp * rowstride;
                        // scale byte lookup follows the same unit mapping: the group byte
                        // lives in the superblock header of the k-group's FIRST k.
                        const int unit0 = parity * 144 + (kgrp >> 3);
                        const int sbi = unit0 >> 5, u = unit0 & 31;
                        device const uchar* blk = pr + (size_t)sbi * (size_t)SBb;
                        const int g = u >> 3;
                        const float eff = float(as_type<half>(ld16(blk))) * (float(blk[2 + g]) * (1.0f / 255.0f));
                        for (int rf = 0; rf < 2; ++rf) {
                            tot[cf][rf][e2] += eff * acc[cf][rf].thread_elements()[e2];
                            acc[cf][rf] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                        }
                    }
                }
            }
        }
        for (int rf = 0; rf < 2; ++rf) {
            const int row = 8 * rf + int(lm.fm);
            if (row < mm) {
                const uint pid = s_pid[row];
                const float rw = topk_w[pid];
                for (int cf = 0; cf < 4; ++cf) {
                    for (int e2 = 0; e2 < 2; ++e2) {
                        const int outcol = colbase + cf * 8 + int(lm.fn) + e2;
                        if (outcol < 2304)
                            y_pairs[ulong(pid) * 2304ul + uint(outcol)] = tot[cf][rf][e2] * rw;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// MoE megakernel v2 (park/handoff): gu + dn of one layer-visit in ONE dispatch.
// n_uniq*144 gu tickets are claimed first, then n_uniq*72 dn tickets, all via an atomic
// ticket so no residency assumption is needed.  A dn tile needs expert y's full h_act row;
// if done[y] < 144 when claimed, the worker PARKS it: the slot index IS the tile column
// (park[y*72 + tx] <- VALID), and the worker moves on to the next ticket.  The TG that
// posts the 144th gu tile of expert y becomes its CLOSER and drains every parked tile.
// Exactly-once is a CAS VALID->CLAIMED per slot.  The parking worker rechecks done[y]
// after storing its flag and self-claims through the same CAS, which closes the only
// lost-wakeup race (closer scanned the slot before the flag landed).  NO cross-threadgroup
// waits exist anywhere in this kernel: even a corrupt meta can produce wrong output but
// cannot wedge the GPU.  (v1 spun on done[y]; on AGX that path wedged the whole channel.)
//
// done[] layout (zeroed by ink_moe_plan / ink_router_topk8_plan_m1):
//   [0..127]   per-expert finished gu-tile counts
//   [128]      ticket counter
//   [129..131] stats: parked, drained, self-claimed
//   [288+]     park[y*72 + tx]: 0 = empty, VALID = parked, CLAIMED|VALID = being run
constant constexpr uint MOE_PARK_BASE = 288u;
constant constexpr uint MOE_PARK_VALID = 0x80000000u;
constant constexpr uint MOE_PARK_CLAIM = 0x40000000u;

kernel void ink_moe_fused_sk23(
    device const uchar* sec4        [[buffer(0)]],
    device const InkExpertDev* ex   [[buffer(1)]],
    device const float* x_in        [[buffer(2)]],
    device const float* topk_w      [[buffer(3)]],
    device const int* uexp          [[buffer(4)]],
    device const int* uoff          [[buffer(5)]],
    device const int* ucnt          [[buffer(6)]],
    device const int* pair_list     [[buffer(7)]],
    device const uint* meta         [[buffer(8)]],
    device float* h_act             [[buffer(9)]],
    device float* y_pairs           [[buffer(10)]],
    device atomic_uint* done        [[buffer(11)]],
    device const uchar* sec4_1      [[buffer(12)]],
    device const uchar* sec4_2      [[buffer(13)]],
    device const uchar* sec4_3      [[buffer(14)]],
    uint tid  [[thread_index_in_threadgroup]]) {
    threadgroup uint s_tk, s_dn, s_cl;
    const uint nu = min(meta[0], 128u);   // clamp: ticket bound <= 27648, y < 128 always
    for (;;) {
        if (tid == 0) s_tk = atomic_fetch_add_explicit(&done[128], 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint tk = s_tk;
        if (tk >= 216u * nu) return;
        if (tk < 144u * nu) {
            // gu tile: (expert slot y = tk/144, row-tile tx = tk%144)
            const int y = int(tk / 144u);
            const int tx = int(tk) - y * 144;
            // garbage-uexp guard: skip the compute but STILL post done[y], so counting
            // (and the closer) stay consistent; wrong output never becomes a wedge.
            if (uexp[y] >= 0 && uexp[y] < 128)
                ink_moe_gu_sk23_tile(sec4, ex, x_in, uexp, uoff, ucnt, pair_list, meta, h_act,
                                     sec4_1, sec4_2, sec4_3, y, tx, tid);
            // publish this tile's h_act writes device-wide, then count it; the TG posting
            // the 144th tile becomes the expert's closer and drains its parked dn tiles.
            threadgroup_barrier(mem_flags::mem_device);
            if (tid == 0) { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst);
                       s_cl = (atomic_fetch_add_explicit(&done[y], 1u, memory_order_relaxed) == 143u) ? 1u : 0u;
                       atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (s_cl == 0u) continue;
            for (;;) {   // closer: claim parked dn tiles of expert y until none remain
                if (tid == 0) {
                    uint found = ~0u;
                    for (uint s = 0; s < 72u; ++s) {
                        device atomic_uint* slot = &done[MOE_PARK_BASE + uint(y) * 72u + s];
                        uint v = atomic_load_explicit(slot, memory_order_relaxed);
                        if (v == MOE_PARK_VALID) {
                            uint exp = MOE_PARK_VALID;
                            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst);
                            if (atomic_compare_exchange_weak_explicit(slot, &exp,
                                    MOE_PARK_VALID | MOE_PARK_CLAIM,
                                    memory_order_relaxed, memory_order_relaxed)) {
                                atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst);
                                found = s;
                                break;
                            }
                        }
                    }
                    if (found != ~0u) atomic_fetch_add_explicit(&done[130], 1u, memory_order_relaxed);
                    s_dn = found;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint s = s_dn;
                if (s == ~0u) break;
                threadgroup_barrier(mem_flags::mem_device);   // parked writer released h_act view via its own fence
                if (uexp[y] >= 0 && uexp[y] < 128)
                    ink_moe_dn_sk23_tile(sec4, ex, topk_w, uexp, uoff, ucnt, pair_list, meta, h_act,
                                         y_pairs, sec4_1, sec4_2, sec4_3, y, int(s), tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            // dn tile: (expert slot y = (tk-144*nu)/72, pair-tile tx = (tk-144*nu)%72)
            const uint dt = tk - 144u * nu;
            const int y = int(dt / 72u);
            const int tx = int(dt) - y * 72;
            const bool e_ok = (uexp[y] >= 0 && uexp[y] < 128);   // uniform load; skip bad experts outright
            if (tid == 0) {
                uint run = e_ok ? 1u : 0u;
                atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst);
                if (e_ok && atomic_load_explicit(&done[y], memory_order_relaxed) < 144u) {
                    // expert not finished: park this tile for the closer (slot == tx).
                    // Seq_cst store the flag, then a +0 RMW on done[y]: if the RMW lands
                    // before the closer's 144th add in the single SC total order, the closer's
                    // SC-add is later in that order, so its drain WILL see
                    // the flag. If it lands after (reads >=144) we self-claim via CAS.
                    device atomic_uint* slot = &done[MOE_PARK_BASE + uint(y) * 72u + uint(tx)];
                    atomic_store_explicit(slot, MOE_PARK_VALID, memory_order_relaxed);
                    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst);   // release the flag
                    atomic_fetch_add_explicit(&done[129], 1u, memory_order_relaxed);
                    if (atomic_fetch_add_explicit(&done[y], 0u, memory_order_relaxed) >= 144u) {
                        // closer already ran (or is running): self-claim through the same CAS
                        uint exp = MOE_PARK_VALID;
                        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst);
                        run = atomic_compare_exchange_weak_explicit(slot, &exp,
                                MOE_PARK_VALID | MOE_PARK_CLAIM,
                                memory_order_relaxed, memory_order_relaxed) ? 1u : 0u;
                        if (run) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst);
                        if (run) atomic_fetch_add_explicit(&done[131], 1u, memory_order_relaxed);
                    } else {
                        run = 0u;   // closer will drain it
                    }
                }
                s_dn = run;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (s_dn == 0u) continue;
            threadgroup_barrier(mem_flags::mem_device);
            ink_moe_dn_sk23_tile(sec4, ex, topk_w, uexp, uoff, ucnt, pair_list, meta, h_act,
                                 y_pairs, sec4_1, sec4_2, sec4_3, y, tx, tid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void ink_moe_dn(
    device const uchar* sec4        [[buffer(0)]],
    device const InkExpertDev* ex   [[buffer(1)]],
    device const float* topk_w      [[buffer(2)]],
    device const int* uexp          [[buffer(3)]],
    device const int* uoff          [[buffer(4)]],
    device const int* ucnt          [[buffer(5)]],
    device const int* pair_list     [[buffer(6)]],
    device const uint* meta         [[buffer(7)]],
    device const float* h_act       [[buffer(8)]],
    device float* y_pairs           [[buffer(9)]],
    device const uchar* sec4_1      [[buffer(10)]],
    device const uchar* sec4_2      [[buffer(11)]],
    device const uchar* sec4_3      [[buffer(12)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int yy = int(tgp.y);
    if (yy >= int(meta[0])) return;
    const uint sg = tid >> 5, lane = tid & 31;
    const int rp = int(tgp.x) * 8 + int(sg);
    if (rp >= 1152) return;

    const int e = uexp[yy], off = uoff[yy], n = ucnt[yy];
    const InkExpertDev ed = ex[e];
    device const uchar* body = ink_sec4_ptr(ed.chunk_idx, sec4, sec4_1, sec4_2, sec4_3) + ed.body_off;

    for (int t0 = 0; t0 < n; t0 += 4) {
        const int mm = min(4, n - t0);
        uint pid[4];
        for (int i = 0; i < mm; ++i) pid[i] = uint(pair_list[off + t0 + i]);
        float a0[4] = {0,0,0,0};
        float a1[4] = {0,0,0,0};
        if (ed.dn_code == 15)      sf4_w2_pair_s<32>(body, ed.dn_off, rp, h_act, pid, mm, int(lane), a0, a1);
        else if (ed.dn_code == 16) mx8_w2_pair_s<32>(body, ed.dn_off, rp, h_act, pid, mm, int(lane), a0, a1);
        else if (ed.dn_code == 20) gguf_w2_pair(body, ed.dn_off, rp, h_act, pid, mm, int(lane), a0, a1);
        else if (ed.dn_code == 2)  sk_w2_paired2<2>(body, ed.dn_off, rp, h_act, pid, mm, int(lane), a0, a1);
        else if (ed.dn_code == 3)  sk_w2_paired2<3>(body, ed.dn_off, rp, h_act, pid, mm, int(lane), a0, a1);
        else if (ed.dn_code == 4)  sk_w2_paired2<4>(body, ed.dn_off, rp, h_act, pid, mm, int(lane), a0, a1);
        else if (ed.dn_code == 5)  sk_w2_paired2<5>(body, ed.dn_off, rp, h_act, pid, mm, int(lane), a0, a1);
        else if (ed.dn_code == 6)  sk_w2_paired2<6>(body, ed.dn_off, rp, h_act, pid, mm, int(lane), a0, a1);
        else if (ed.dn_code == 8)  sk_w2_paired2<8>(body, ed.dn_off, rp, h_act, pid, mm, int(lane), a0, a1);

        for (int i = 0; i < mm; ++i) {
            const float v0 = simd_sum(a0[i]);
            const float v1 = simd_sum(a1[i]);
            if (lane == 0) {
                const float rw = topk_w[pid[i]];
                const ulong yb = ulong(pid[i]) * 2304ul + uint(2 * rp);
                y_pairs[yb]     = v0 * rw;
                y_pairs[yb + 1] = v1 * rw;
            }
        }
    }
}

kernel void ink_moe_reduce8(
    device const float* y_pairs [[buffer(0)]],
    device float* moe_out       [[buffer(1)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int m = int(tgp.x);
    const int d = int(tgp.y) * 256 + int(tid);
    if (d >= 2304) return;
    float s = 0.0f;
    for (int k = 0; k < 8; ++k) s += y_pairs[((size_t)m * 8 + k) * 2304 + d];
    moe_out[(size_t)m * 2304 + d] = s;
}

// ---- Low-Register ZERO-IDLE-LANE Specialized SF4, MX8 & S2/S3/S4_K MoE Shaders ----
// Each shader checks its target codec on line 1 so mixed layers (SQ-15/SQ-10) can run ALL active
// codecs CONCURRENTLY with ZERO megakernel register spill!
// SF4 w13: 16 lanes/pair (16 pairs/TG -> grid.x = 72), 144 = 9*16 exact iters!
kernel void ink_moe_gu_sf4(
    device const uchar* sec4        [[buffer(0)]],
    device const InkExpertDev* ex   [[buffer(1)]],
    device const float* x_in        [[buffer(2)]],
    device const int* uexp          [[buffer(3)]],
    device const int* uoff          [[buffer(4)]],
    device const int* ucnt          [[buffer(5)]],
    device const int* pair_list     [[buffer(6)]],
    device const uint* meta         [[buffer(7)]],
    device float* h_act             [[buffer(8)]],
    device const uchar* sec4_1      [[buffer(9)]],
    device const uchar* sec4_2      [[buffer(10)]],
    device const uchar* sec4_3      [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int y = int(tgp.y);
    if (y >= int(meta[0])) return;
    const int e = uexp[y];
    const InkExpertDev ed = ex[e];
    if (ed.gu_code != 15) return;
    const uint hid = tid >> 4, lane16 = tid & 15u;
    const int r = int(tgp.x) * 16 + int(hid);
    if (r >= 1152) return;
    const int off = uoff[y], n = ucnt[y];
    device const uchar* body = ink_sec4_ptr(ed.chunk_idx, sec4, sec4_1, sec4_2, sec4_3) + ed.body_off;
    const bool is_sk_dn = (ed.dn_code != 15 && ed.dn_code != 16 && ed.dn_code != 20);
    const float inv_sq = is_sk_dn ? (1.0f / float(as_type<half>(ld16(body + 2 * r)))) : 1.0f;
    if (n == 1) {
        const uint pid0 = uint(pair_list[off]), tk0 = pid0 >> 3u;
        float ag0 = 0.0f, au0 = 0.0f;
        sf4_w13_chunk_s<16>(body, r, x_in, &tk0, 1, int(lane16), &ag0, &au0);
        const float g = moe_sum16(ag0), u = moe_sum16(au0);
        if (lane16 == 0) h_act[ulong(pid0) * 1152ul + uint(r)] = situ_act(g, u) * inv_sq;
        return;
    }
    for (int t0 = 0; t0 < n; t0 += 4) {
        const int mm = min(4, n - t0);
        uint pid[4], tk[4];
        for (int i = 0; i < mm; ++i) { pid[i] = uint(pair_list[off + t0 + i]); tk[i] = pid[i] >> 3u; }
        float ag[4] = {0,0,0,0}, au[4] = {0,0,0,0};
        sf4_w13_chunk_s<16>(body, r, x_in, tk, mm, int(lane16), ag, au);
        for (int i = 0; i < mm; ++i) {
            const float g = moe_sum16(ag[i]), u = moe_sum16(au[i]);
            if (lane16 == 0) h_act[ulong(pid[i]) * 1152ul + uint(r)] = situ_act(g, u) * inv_sq;
        }
    }
}

// SF4 w2: 8 lanes/pair (32 pairs/TG -> grid.x = 36), 72 = 9*8 exact iters!
kernel void ink_moe_dn_sf4(
    device const uchar* sec4        [[buffer(0)]],
    device const InkExpertDev* ex   [[buffer(1)]],
    device const float* topk_w      [[buffer(2)]],
    device const int* uexp          [[buffer(3)]],
    device const int* uoff          [[buffer(4)]],
    device const int* ucnt          [[buffer(5)]],
    device const int* pair_list     [[buffer(6)]],
    device const uint* meta         [[buffer(7)]],
    device const float* h_act       [[buffer(8)]],
    device float* y_pairs           [[buffer(9)]],
    device const uchar* sec4_1      [[buffer(10)]],
    device const uchar* sec4_2      [[buffer(11)]],
    device const uchar* sec4_3      [[buffer(12)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int yy = int(tgp.y);
    if (yy >= int(meta[0])) return;
    const int e = uexp[yy];
    const InkExpertDev ed = ex[e];
    if (ed.dn_code != 15) return;
    const uint qid = tid >> 3, lane8 = tid & 7u;
    const int rp = int(tgp.x) * 32 + int(qid);
    if (rp >= 1152) return;
    const int off = uoff[yy], n = ucnt[yy];
    device const uchar* body = ink_sec4_ptr(ed.chunk_idx, sec4, sec4_1, sec4_2, sec4_3) + ed.body_off;
    if (n == 1) {
        const uint pid0 = uint(pair_list[off]);
        float a0 = 0.0f, a1 = 0.0f;
        sf4_w2_pair_s<8>(body, ed.dn_off, rp, h_act, &pid0, 1, int(lane8), &a0, &a1);
        const float v0 = moe_sum8(a0), v1 = moe_sum8(a1);
        if (lane8 == 0) {
            const float rw = topk_w[pid0];
            y_pairs[ulong(pid0) * 2304ul + uint(2 * rp)]     = v0 * rw;
            y_pairs[ulong(pid0) * 2304ul + uint(2 * rp + 1)] = v1 * rw;
        }
        return;
    }
    for (int t0 = 0; t0 < n; t0 += 4) {
        const int mm = min(4, n - t0);
        uint pid[4];
        for (int i = 0; i < mm; ++i) pid[i] = uint(pair_list[off + t0 + i]);
        float a0[4] = {0,0,0,0}, a1[4] = {0,0,0,0};
        sf4_w2_pair_s<8>(body, ed.dn_off, rp, h_act, pid, mm, int(lane8), a0, a1);
        for (int i = 0; i < mm; ++i) {
            const float v0 = moe_sum8(a0[i]), v1 = moe_sum8(a1[i]);
            if (lane8 == 0) {
                const float rw = topk_w[pid[i]];
                y_pairs[ulong(pid[i]) * 2304ul + uint(2 * rp)]     = v0 * rw;
                y_pairs[ulong(pid[i]) * 2304ul + uint(2 * rp + 1)] = v1 * rw;
            }
        }
    }
}

// MX8 w13: 32 lanes/pair (8 pairs/TG -> grid.x = 144), 288 = 9*32 exact iters!
kernel void ink_moe_gu_mx8(
    device const uchar* sec4        [[buffer(0)]],
    device const InkExpertDev* ex   [[buffer(1)]],
    device const float* x_in        [[buffer(2)]],
    device const int* uexp          [[buffer(3)]],
    device const int* uoff          [[buffer(4)]],
    device const int* ucnt          [[buffer(5)]],
    device const int* pair_list     [[buffer(6)]],
    device const uint* meta         [[buffer(7)]],
    device float* h_act             [[buffer(8)]],
    device const uchar* sec4_1      [[buffer(9)]],
    device const uchar* sec4_2      [[buffer(10)]],
    device const uchar* sec4_3      [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int y = int(tgp.y);
    if (y >= int(meta[0])) return;
    const int e = uexp[y];
    const InkExpertDev ed = ex[e];
    if (ed.gu_code != 16) return;
    const uint sg = tid >> 5, lane = tid & 31;
    const int r = int(tgp.x) * 8 + int(sg);
    if (r >= 1152) return;
    const int off = uoff[y], n = ucnt[y];
    device const uchar* body = ink_sec4_ptr(ed.chunk_idx, sec4, sec4_1, sec4_2, sec4_3) + ed.body_off;
    if (n == 1) {
        const uint pid0 = uint(pair_list[off]), tk0 = pid0 >> 3u;
        float ag0 = 0.0f, au0 = 0.0f;
        mx8_w13_chunk(body, r, x_in, &tk0, 1, int(lane), &ag0, &au0);
        const float g = simd_sum(ag0), u = simd_sum(au0);
        if (lane == 0) h_act[ulong(pid0) * 1152ul + uint(r)] = situ_act(g, u);
        return;
    }
    for (int t0 = 0; t0 < n; t0 += 8) {
        const int mm = min(8, n - t0);
        uint pid[8], tk[8];
        for (int i = 0; i < mm; ++i) { pid[i] = uint(pair_list[off + t0 + i]); tk[i] = pid[i] >> 3u; }
        float ag[8] = {0,0,0,0,0,0,0,0}, au[8] = {0,0,0,0,0,0,0,0};
        mx8_w13_chunk(body, r, x_in, tk, mm, int(lane), ag, au);
        for (int i = 0; i < mm; ++i) {
            const float g = simd_sum(ag[i]), u = simd_sum(au[i]);
            if (lane == 0) h_act[ulong(pid[i]) * 1152ul + uint(r)] = situ_act(g, u);
        }
    }
}

// MX8 w2: 16 lanes/pair (16 pairs/TG -> grid.x = 72), 144 = 9*16 exact iters!
kernel void ink_moe_dn_mx8(
    device const uchar* sec4        [[buffer(0)]],
    device const InkExpertDev* ex   [[buffer(1)]],
    device const float* topk_w      [[buffer(2)]],
    device const int* uexp          [[buffer(3)]],
    device const int* uoff          [[buffer(4)]],
    device const int* ucnt          [[buffer(5)]],
    device const int* pair_list     [[buffer(6)]],
    device const uint* meta         [[buffer(7)]],
    device const float* h_act       [[buffer(8)]],
    device float* y_pairs           [[buffer(9)]],
    device const uchar* sec4_1      [[buffer(10)]],
    device const uchar* sec4_2      [[buffer(11)]],
    device const uchar* sec4_3      [[buffer(12)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int yy = int(tgp.y);
    if (yy >= int(meta[0])) return;
    const int e = uexp[yy];
    const InkExpertDev ed = ex[e];
    if (ed.dn_code != 16) return;
    const uint hid = tid >> 4, lane16 = tid & 15u;
    const int rp = int(tgp.x) * 16 + int(hid);
    if (rp >= 1152) return;
    const int off = uoff[yy], n = ucnt[yy];
    device const uchar* body = ink_sec4_ptr(ed.chunk_idx, sec4, sec4_1, sec4_2, sec4_3) + ed.body_off;
    if (n == 1) {
        const uint pid0 = uint(pair_list[off]);
        float a0 = 0.0f, a1 = 0.0f;
        mx8_w2_pair_s<16>(body, ed.dn_off, rp, h_act, &pid0, 1, int(lane16), &a0, &a1);
        const float v0 = moe_sum16(a0), v1 = moe_sum16(a1);
        if (lane16 == 0) {
            const float rw = topk_w[pid0];
            y_pairs[ulong(pid0) * 2304ul + uint(2 * rp)]     = v0 * rw;
            y_pairs[ulong(pid0) * 2304ul + uint(2 * rp + 1)] = v1 * rw;
        }
        return;
    }
    for (int t0 = 0; t0 < n; t0 += 8) {
        const int mm = min(8, n - t0);
        uint pid[8];
        for (int i = 0; i < mm; ++i) pid[i] = uint(pair_list[off + t0 + i]);
        float a0[8] = {0,0,0,0,0,0,0,0}, a1[8] = {0,0,0,0,0,0,0,0};
        mx8_w2_pair_s<16>(body, ed.dn_off, rp, h_act, pid, mm, int(lane16), a0, a1);
        for (int i = 0; i < mm; ++i) {
            const float v0 = moe_sum16(a0[i]), v1 = moe_sum16(a1[i]);
            if (lane16 == 0) {
                const float rw = topk_w[pid[i]];
                y_pairs[ulong(pid[i]) * 2304ul + uint(2 * rp)]     = v0 * rw;
                y_pairs[ulong(pid[i]) * 2304ul + uint(2 * rp + 1)] = v1 * rw;
            }
        }
    }
}

// Low-register specialized S2_K / S3_K / S4_K / S5_K MoE shaders for SQ-10 & SQ-15!
template <int F>
kernel void ink_moe_gu_sk_t(
    device const uchar* sec4        [[buffer(0)]],
    device const InkExpertDev* ex   [[buffer(1)]],
    device const float* x_in        [[buffer(2)]],
    device const int* uexp          [[buffer(3)]],
    device const int* uoff          [[buffer(4)]],
    device const int* ucnt          [[buffer(5)]],
    device const int* pair_list     [[buffer(6)]],
    device const uint* meta         [[buffer(7)]],
    device float* h_act             [[buffer(8)]],
    device const uchar* sec4_1      [[buffer(9)]],
    device const uchar* sec4_2      [[buffer(10)]],
    device const uchar* sec4_3      [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int y = int(tgp.y);
    if (y >= int(meta[0])) return;
    const int e = uexp[y];
    const InkExpertDev ed = ex[e];
    if (ed.gu_code != F) return;
    const uint sg = tid >> 5, lane = tid & 31;
    const int r = int(tgp.x) * 8 + int(sg);
    if (r >= 1152) return;
    const int off = uoff[y], n = ucnt[y];
    device const uchar* body = ink_sec4_ptr(ed.chunk_idx, sec4, sec4_1, sec4_2, sec4_3) + ed.body_off;
    const bool is_sk_dn = (ed.dn_code != 15 && ed.dn_code != 16 && ed.dn_code != 20);
    const float inv_sq = is_sk_dn ? (1.0f / float(as_type<half>(ld16(body + 2 * r)))) : 1.0f;
    if (n == 1) {
        const uint pid0 = uint(pair_list[off]), tk0 = pid0 >> 3u;
        float ag0 = 0.0f, au0 = 0.0f;
        sk_w13_chunk<F>(body, r, x_in, &tk0, 1, int(lane), &ag0, &au0);
        const float g = simd_sum(ag0), u = simd_sum(au0);
        if (lane == 0) h_act[ulong(pid0) * 1152ul + uint(r)] = situ_act(g, u) * inv_sq;
        return;
    }
    for (int t0 = 0; t0 < n; t0 += 4) {
        const int mm = min(4, n - t0);
        uint pid[4], tk[4];
        for (int i = 0; i < mm; ++i) { pid[i] = uint(pair_list[off + t0 + i]); tk[i] = pid[i] >> 3u; }
        float ag[4] = {0,0,0,0}, au[4] = {0,0,0,0};
        sk_w13_chunk<F>(body, r, x_in, tk, mm, int(lane), ag, au);
        for (int i = 0; i < mm; ++i) {
            const float g = simd_sum(ag[i]), u = simd_sum(au[i]);
            if (lane == 0) h_act[ulong(pid[i]) * 1152ul + uint(r)] = situ_act(g, u) * inv_sq;
        }
    }
}

template <int F>
kernel void ink_moe_dn_sk_t(
    device const uchar* sec4        [[buffer(0)]],
    device const InkExpertDev* ex   [[buffer(1)]],
    device const float* topk_w      [[buffer(2)]],
    device const int* uexp          [[buffer(3)]],
    device const int* uoff          [[buffer(4)]],
    device const int* ucnt          [[buffer(5)]],
    device const int* pair_list     [[buffer(6)]],
    device const uint* meta         [[buffer(7)]],
    device const float* h_act       [[buffer(8)]],
    device float* y_pairs           [[buffer(9)]],
    device const uchar* sec4_1      [[buffer(10)]],
    device const uchar* sec4_2      [[buffer(11)]],
    device const uchar* sec4_3      [[buffer(12)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int yy = int(tgp.y);
    if (yy >= int(meta[0])) return;
    const int e = uexp[yy];
    const InkExpertDev ed = ex[e];
    if (ed.dn_code != F) return;
    const uint sg = tid >> 5, lane = tid & 31;
    const int rp = int(tgp.x) * 8 + int(sg);
    if (rp >= 1152) return;
    const int off = uoff[yy], n = ucnt[yy];
    device const uchar* body = ink_sec4_ptr(ed.chunk_idx, sec4, sec4_1, sec4_2, sec4_3) + ed.body_off;
    if (n == 1) {
        const uint pid0 = uint(pair_list[off]);
        float a0 = 0.0f, a1 = 0.0f;
        sk_w2_paired2<F>(body, ed.dn_off, rp, h_act, &pid0, 1, int(lane), &a0, &a1);
        const float v0 = simd_sum(a0), v1 = simd_sum(a1);
        if (lane == 0) {
            const float rw = topk_w[pid0];
            y_pairs[ulong(pid0) * 2304ul + uint(2 * rp)]     = v0 * rw;
            y_pairs[ulong(pid0) * 2304ul + uint(2 * rp + 1)] = v1 * rw;
        }
        return;
    }
    for (int t0 = 0; t0 < n; t0 += 4) {
        const int mm = min(4, n - t0);
        uint pid[4];
        for (int i = 0; i < mm; ++i) pid[i] = uint(pair_list[off + t0 + i]);
        float a0[4] = {0,0,0,0}, a1[4] = {0,0,0,0};
        sk_w2_paired2<F>(body, ed.dn_off, rp, h_act, pid, mm, int(lane), a0, a1);
        for (int i = 0; i < mm; ++i) {
            const float v0 = simd_sum(a0[i]), v1 = simd_sum(a1[i]);
            if (lane == 0) {
                const float rw = topk_w[pid[i]];
                y_pairs[ulong(pid[i]) * 2304ul + uint(2 * rp)]     = v0 * rw;
                y_pairs[ulong(pid[i]) * 2304ul + uint(2 * rp + 1)] = v1 * rw;
            }
        }
    }
}

template [[host_name("ink_moe_gu_sk2")]] kernel decltype(ink_moe_gu_sk_t<2>) ink_moe_gu_sk_t<2>;
template [[host_name("ink_moe_dn_sk2")]] kernel decltype(ink_moe_dn_sk_t<2>) ink_moe_dn_sk_t<2>;
template [[host_name("ink_moe_gu_sk3")]] kernel decltype(ink_moe_gu_sk_t<3>) ink_moe_gu_sk_t<3>;
template [[host_name("ink_moe_dn_sk3")]] kernel decltype(ink_moe_dn_sk_t<3>) ink_moe_dn_sk_t<3>;
template [[host_name("ink_moe_gu_sk4")]] kernel decltype(ink_moe_gu_sk_t<4>) ink_moe_gu_sk_t<4>;
template [[host_name("ink_moe_dn_sk4")]] kernel decltype(ink_moe_dn_sk_t<4>) ink_moe_dn_sk_t<4>;
template [[host_name("ink_moe_gu_sk5")]] kernel decltype(ink_moe_gu_sk_t<5>) ink_moe_gu_sk_t<5>;
template [[host_name("ink_moe_dn_sk5")]] kernel decltype(ink_moe_dn_sk_t<5>) ink_moe_dn_sk_t<5>;

// ---- Ultra-Lean SQ-10 Mixed {S2_K, S3_K, SF4} MoE Shaders (minimal registers -> max M4 occupancy!) ----
// w13: 8 rows/TG (grid.x=144), 32 lanes/row -> LUT-accelerated S3_K/S2_K + SF4 fallback!
// ============================================================================
// Threadgroup-staged MoE gate/up decoder: the 8 rows a threadgroup handles are
// CONTIGUOUS in memory (rows 2*r0..2*r0+15 of the w13 block). Stage them with
// dense aligned wide loads into threadgroup memory, then decode on-chip.
// Rationale: device-memory strided uchar2 LUT reads expose DRAM inefficiency;
// the staging copy is a dense streaming read at full bandwidth. Math identical.
// ============================================================================

// Decode gate+up for one row pair from a threadgroup-staged byte region.
// Layout in `sw`: row-pair-major, row stride rowb = 9*sb_bytes, same byte layout as device.
template <int F>
static inline void sk_w13_chunk_stg(
    threadgroup const uchar* sw, int lr, threadgroup const float* xs_in,
    thread const uint* tk, int mm, int lane, thread float* ag, thread float* au,
    device const float* x_in) {
    constexpr int SB = sk_sb_bytes(F);
    const int rowb = 9 * SB;
    threadgroup const uchar* rg = sw + (size_t)(2 * lr) * rowb;
    threadgroup const uchar* ru = sw + (size_t)(2 * lr + 1) * rowb;
    const int u = lane, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
    for (int unit = lane; unit < 288; unit += 32) {
        const int sbi = unit >> 5;
        threadgroup const uchar* bg = rg + sbi * SB;
        threadgroup const uchar* bu = ru + sbi * SB;
        const ushort hg0 = ushort(bg[0]) | (ushort(bg[1]) << 8);
        const ushort hu0 = ushort(bu[0]) | (ushort(bu[1]) << 8);
        const float effg = float(as_type<half>(hg0)) * (float(bg[2 + g]) * (1.0f / 255.0f));
        const float effu = float(as_type<half>(hu0)) * (float(bu[2 + g]) * (1.0f / 255.0f));
        float4 wg0, wg1, wu0, wu1;
        if (F == 2) {
            threadgroup const uchar* pgg = bg + 6 + (j >> 2);
            threadgroup const uchar* pgu = bu + 6 + (j >> 2);
            wg0 = float4(kS2Lut[pgg[0]]);
            wg1 = float4(kS2Lut[pgg[1]]);
            wu0 = float4(kS2Lut[pgu[0]]);
            wu1 = float4(kS2Lut[pgu[1]]);
        } else {
            threadgroup const uchar* pgg = bg + 6 + (j >> 2);
            threadgroup const uchar* pgu = bu + 6 + (j >> 2);
            const uint hg = uint(bg[6 + 64 + (j >> 3)]);
            const uint hu = uint(bu[6 + 64 + (j >> 3)]);
            wg0 = float4(kS2Lut[pgg[0]] + kS3Hi[hg & 15u]);
            wg1 = float4(kS2Lut[pgg[1]] + kS3Hi[hg >> 4]);
            wu0 = float4(kS2Lut[pgu[0]] + kS3Hi[hu & 15u]);
            wu1 = float4(kS2Lut[pgu[1]] + kS3Hi[hu >> 4]);
        }
        for (int i = 0; i < mm; ++i) {
            device const float4* xp = (device const float4*)(x_in + ulong(tk[i]) * 2304ul + uint(sbi * 256 + j));
            const float4 x0 = xp[0], x1 = xp[1];
            ag[i] = fma(effg, dot(wg0, x0) + dot(wg1, x1), ag[i]);
            au[i] = fma(effu, dot(wu0, x0) + dot(wu1, x1), au[i]);
        }
    }
}

// Staged-weight variant of ink_moe_gu_sk23. Same grid/args/outputs.
kernel void ink_moe_gu_sk23_stg(
    device const uchar* sec4        [[buffer(0)]],
    device const InkExpertDev* ex   [[buffer(1)]],
    device const float* x_in        [[buffer(2)]],
    device const int* uexp          [[buffer(3)]],
    device const int* uoff          [[buffer(4)]],
    device const int* ucnt          [[buffer(5)]],
    device const int* pair_list     [[buffer(6)]],
    device const uint* meta         [[buffer(7)]],
    device float* h_act             [[buffer(8)]],
    device const uchar* sec4_1      [[buffer(9)]],
    device const uchar* sec4_2      [[buffer(10)]],
    device const uchar* sec4_3      [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int y = int(tgp.y);
    if (y >= int(meta[0])) return;
    const uint sg = tid >> 5, lane = tid & 31;
    const int r = int(tgp.x) * 8 + int(sg);
    if (r >= 1152) return;
    const int e = uexp[y], off = uoff[y], n = ucnt[y];
    const InkExpertDev ed = ex[e];
    device const uchar* body = ink_sec4_ptr(ed.chunk_idx, sec4, sec4_1, sec4_2, sec4_3) + ed.body_off;
    const bool is_sk_dn = (ed.dn_code != 15 && ed.dn_code != 16 && ed.dn_code != 20);
    const float inv_sq = is_sk_dn ? (1.0f / float(as_type<half>(ld16(body + 2 * r)))) : 1.0f;

    // Only handle sk2/sk3 gate/up here; sf4 experts fall back to per-expert row groups
    // in practice uniform layers use sk23 path only (dispatch-time guard keeps sf4 out).
    const int sb_gu = (ed.gu_code == 3) ? 102 : 70;
    const int rowb = 9 * sb_gu;
    const int r0 = int(tgp.x) * 8;                       // first row of this threadgroup
    const int rows = min(8, 1152 - r0);
    // Stage rows 2*r0 .. 2*r0+15 contiguous region: base + 16*r0*rowb, length 16*rows*rowb/rows
    // careful: rows 2r..2r+1 for r in [r0, r0+rows) => byte range [2*r0*rowb, (2*(r0+rows))*rowb)
    threadgroup uchar stage[8 * 2 * 9 * 102 + 64];   // worst case F=3: 14688 + slack
    {
        device const uchar* src = body + 2304 + (size_t)(2 * r0) * rowb;
        const int total = 2 * rows * rowb;
        for (int i = int(tid) * 2; i < total; i += 512) {
            stage[i] = src[i];
            stage[i + 1] = src[i + 1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (n == 1) {
        const uint pid0 = uint(pair_list[off]), tk0 = pid0 >> 3u;
        float ag0 = 0.0f, au0 = 0.0f;
        const int lr = r - r0;
        if (ed.gu_code == 3)      sk_w13_chunk_stg<3>(stage, lr, nullptr, &tk0, 1, int(lane), &ag0, &au0, x_in);
        else if (ed.gu_code == 2) sk_w13_chunk_stg<2>(stage, lr, nullptr, &tk0, 1, int(lane), &ag0, &au0, x_in);
        else {
            // sf4 fallback: direct device decode
            sf4_w13_chunk_s<32>(body, r, x_in, &tk0, 1, int(lane), &ag0, &au0);
        }
        const float g2 = simd_sum(ag0), u2 = simd_sum(au0);
        if (lane == 0) h_act[ulong(pid0) * 1152ul + uint(r)] = situ_act(g2, u2) * inv_sq;
        return;
    }
    for (int t0 = 0; t0 < n; t0 += 4) {
        const int mm = min(4, n - t0);
        uint pid[4], tk[4];
        for (int i = 0; i < mm; ++i) { pid[i] = uint(pair_list[off + t0 + i]); tk[i] = pid[i] >> 3u; }
        float ag[4] = {0,0,0,0}, au[4] = {0,0,0,0};
        const int lr = r - r0;
        if (ed.gu_code == 3)      sk_w13_chunk_stg<3>(stage, lr, nullptr, tk, mm, int(lane), ag, au, x_in);
        else if (ed.gu_code == 2) sk_w13_chunk_stg<2>(stage, lr, nullptr, tk, mm, int(lane), ag, au, x_in);
        else                      sf4_w13_chunk_s<32>(body, r, x_in, tk, mm, int(lane), ag, au);
        for (int i = 0; i < mm; ++i) {
            const float g2 = simd_sum(ag[i]), u2 = simd_sum(au[i]);
            if (lane == 0) h_act[ulong(pid[i]) * 1152ul + uint(r)] = situ_act(g2, u2) * inv_sq;
        }
    }
}

// Lane-run (LR) layout variant of the sk23 gate/up decode. The pack was byte-permuted
// offline: each row is now [54B superblock-scale header][32 lane runs], where lane u's
// run holds its 9 superblock chunks contiguously (F2: 2B/chunk, F3: 3B/chunk incl. hi byte).
// Lane reads become dense sequential streams; warp memory transactions cover contiguous
// spans instead of strided fragments. Math identical - pure byte rearrangement.
template <int F>
static inline void sk_w13_chunk_lr(
    device const uchar* body, int r, device const float* x_in,
    thread const uint* tk, int mm, int lane, thread float* ag, thread float* au) {
    constexpr int CHUNK = (F == 3) ? 3 : 2;
    constexpr int RUNLEN = 9 * CHUNK;
    const int rowb = 9 * sk_sb_bytes(F);   // same row size as original layout
    device const uchar* gu = body + 2304;
    device const uchar* rg = gu + (size_t)(2 * r) * rowb;
    device const uchar* ru = gu + (size_t)(2 * r + 1) * rowb;
    const int u = lane, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
    device const uchar* rung = rg + 54 + u * RUNLEN;
    device const uchar* runu = ru + 54 + u * RUNLEN;
    for (int unit = lane; unit < 288; unit += 32) {
        const int sbi = unit >> 5;
        device const uchar* hg0 = rg + sbi * 6;
        device const uchar* hu0 = ru + sbi * 6;
        const float effg = float(as_type<half>(ld16(hg0))) * (float(hg0[2 + g]) * (1.0f / 255.0f));
        const float effu = float(as_type<half>(ld16(hu0))) * (float(hu0[2 + g]) * (1.0f / 255.0f));
        device const uchar* cg = rung + sbi * CHUNK;
        device const uchar* cu = runu + sbi * CHUNK;
        float4 wg0, wg1, wu0, wu1;
        if (F == 2) {
            wg0 = float4(kS2Lut[cg[0]]);
            wg1 = float4(kS2Lut[cg[1]]);
            wu0 = float4(kS2Lut[cu[0]]);
            wu1 = float4(kS2Lut[cu[1]]);
        } else {
            const uint hg = uint(cg[2]);
            const uint hu = uint(cu[2]);
            wg0 = float4(kS2Lut[cg[0]] + kS3Hi[hg & 15u]);
            wg1 = float4(kS2Lut[cg[1]] + kS3Hi[hg >> 4]);
            wu0 = float4(kS2Lut[cu[0]] + kS3Hi[hu & 15u]);
            wu1 = float4(kS2Lut[cu[1]] + kS3Hi[hu >> 4]);
        }
        for (int i = 0; i < mm; ++i) {
            device const float4* xp = (device const float4*)(x_in + ulong(tk[i]) * 2304ul + uint(sbi * 256 + j));
            const float4 x0 = xp[0], x1 = xp[1];
            ag[i] = fma(effg, dot(wg0, x0) + dot(wg1, x1), ag[i]);
            au[i] = fma(effu, dot(wu0, x0) + dot(wu1, x1), au[i]);
        }
    }
}

// LR-layout variant of ink_moe_gu_sk23. Identical signature/behavior on a lane-run pack.
kernel void ink_moe_gu_sk23_lr(
    device const uchar* sec4        [[buffer(0)]],
    device const InkExpertDev* ex   [[buffer(1)]],
    device const float* x_in        [[buffer(2)]],
    device const int* uexp          [[buffer(3)]],
    device const int* uoff          [[buffer(4)]],
    device const int* ucnt          [[buffer(5)]],
    device const int* pair_list     [[buffer(6)]],
    device const uint* meta         [[buffer(7)]],
    device float* h_act             [[buffer(8)]],
    device const uchar* sec4_1      [[buffer(9)]],
    device const uchar* sec4_2      [[buffer(10)]],
    device const uchar* sec4_3      [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int y = int(tgp.y);
    if (y >= int(meta[0])) return;
    const uint sg = tid >> 5, lane = tid & 31;
    const int r = int(tgp.x) * 8 + int(sg);
    if (r >= 1152) return;
    const int e = uexp[y], off = uoff[y], n = ucnt[y];
    const InkExpertDev ed = ex[e];
    device const uchar* body = ink_sec4_ptr(ed.chunk_idx, sec4, sec4_1, sec4_2, sec4_3) + ed.body_off;
    const bool is_sk_dn = (ed.dn_code != 15 && ed.dn_code != 16 && ed.dn_code != 20);
    const float inv_sq = is_sk_dn ? (1.0f / float(as_type<half>(ld16(body + 2 * r)))) : 1.0f;

    if (n == 1) {
        const uint pid0 = uint(pair_list[off]), tk0 = pid0 >> 3u;
        float ag0 = 0.0f, au0 = 0.0f;
        if (ed.gu_code == 3)      sk_w13_chunk_lr<3>(body, r, x_in, &tk0, 1, int(lane), &ag0, &au0);
        else if (ed.gu_code == 2) sk_w13_chunk_lr<2>(body, r, x_in, &tk0, 1, int(lane), &ag0, &au0);
        else                      sf4_w13_chunk_s<32>(body, r, x_in, &tk0, 1, int(lane), &ag0, &au0);
        const float g2 = simd_sum(ag0), u2 = simd_sum(au0);
        if (lane == 0) h_act[ulong(pid0) * 1152ul + uint(r)] = situ_act(g2, u2) * inv_sq;
        return;
    }
    for (int t0 = 0; t0 < n; t0 += 4) {
        const int mm = min(4, n - t0);
        uint pid[4], tk[4];
        for (int i = 0; i < mm; ++i) { pid[i] = uint(pair_list[off + t0 + i]); tk[i] = pid[i] >> 3u; }
        float ag[4] = {0,0,0,0}, au[4] = {0,0,0,0};
        if (ed.gu_code == 3)      sk_w13_chunk_lr<3>(body, r, x_in, tk, mm, int(lane), ag, au);
        else if (ed.gu_code == 2) sk_w13_chunk_lr<2>(body, r, x_in, tk, mm, int(lane), ag, au);
        else                      sf4_w13_chunk_s<32>(body, r, x_in, tk, mm, int(lane), ag, au);
        for (int i = 0; i < mm; ++i) {
            const float g2 = simd_sum(ag[i]), u2 = simd_sum(au[i]);
            if (lane == 0) h_act[ulong(pid[i]) * 1152ul + uint(r)] = situ_act(g2, u2) * inv_sq;
        }
    }
}

kernel void ink_moe_gu_sk23(
    device const uchar* sec4        [[buffer(0)]],
    device const InkExpertDev* ex   [[buffer(1)]],
    device const float* x_in        [[buffer(2)]],
    device const int* uexp          [[buffer(3)]],
    device const int* uoff          [[buffer(4)]],
    device const int* ucnt          [[buffer(5)]],
    device const int* pair_list     [[buffer(6)]],
    device const uint* meta         [[buffer(7)]],
    device float* h_act             [[buffer(8)]],
    device const uchar* sec4_1      [[buffer(9)]],
    device const uchar* sec4_2      [[buffer(10)]],
    device const uchar* sec4_3      [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int y = int(tgp.y);
    if (y >= int(meta[0])) return;
    const uint sg = tid >> 5, lane = tid & 31;
    const int r = int(tgp.x) * 8 + int(sg);
    if (r >= 1152) return;
    const int e = uexp[y], off = uoff[y], n = ucnt[y];
    const InkExpertDev ed = ex[e];
    device const uchar* body = ink_sec4_ptr(ed.chunk_idx, sec4, sec4_1, sec4_2, sec4_3) + ed.body_off;
    const bool is_sk_dn = (ed.dn_code != 15 && ed.dn_code != 16 && ed.dn_code != 20);
    const float inv_sq = is_sk_dn ? (1.0f / float(as_type<half>(ld16(body + 2 * r)))) : 1.0f;

    if (n == 1) {
        const uint pid0 = uint(pair_list[off]), tk0 = pid0 >> 3u;
        float ag0 = 0.0f, au0 = 0.0f;
        if (ed.gu_code == 3)      sk_w13_chunk<3>(body, r, x_in, &tk0, 1, int(lane), &ag0, &au0);
        else if (ed.gu_code == 2) sk_w13_chunk<2>(body, r, x_in, &tk0, 1, int(lane), &ag0, &au0);
        else                      sf4_w13_chunk_s<32>(body, r, x_in, &tk0, 1, int(lane), &ag0, &au0);
        const float g = simd_sum(ag0), u = simd_sum(au0);
        if (lane == 0) h_act[ulong(pid0) * 1152ul + uint(r)] = situ_act(g, u) * inv_sq;
        return;
    }
    if (n >= 2) {
        threadgroup float sX[4 * 256];
        for (int t0 = 0; t0 < n; t0 += 4) {
            const int mm = min(4, n - t0);
            uint pid[4], tk[4];
            for (int i = 0; i < mm; ++i) { pid[i] = uint(pair_list[off + t0 + i]); tk[i] = pid[i] >> 3u; }
            float ag[4] = {0,0,0,0}, au[4] = {0,0,0,0};
            if (ed.gu_code == 3)      sk_w13_chunk_tg<3>(body, r, x_in, tk, mm, int(lane), int(tid), sX, ag, au);
            else if (ed.gu_code == 2) sk_w13_chunk_tg<2>(body, r, x_in, tk, mm, int(lane), int(tid), sX, ag, au);
            else                      sf4_w13_chunk_s<32>(body, r, x_in, tk, mm, int(lane), ag, au);
            for (int i = 0; i < mm; ++i) {
                const float g = simd_sum(ag[i]), u = simd_sum(au[i]);
                if (lane == 0) h_act[ulong(pid[i]) * 1152ul + uint(r)] = situ_act(g, u) * inv_sq;
            }
        }
        return;
    }
    for (int t0 = 0; t0 < n; t0 += 4) {
        const int mm = min(4, n - t0);
        uint pid[4], tk[4];
        for (int i = 0; i < mm; ++i) { pid[i] = uint(pair_list[off + t0 + i]); tk[i] = pid[i] >> 3u; }
        float ag[4] = {0,0,0,0}, au[4] = {0,0,0,0};
        if (ed.gu_code == 3)      sk_w13_chunk<3>(body, r, x_in, tk, mm, int(lane), ag, au);
        else if (ed.gu_code == 2) sk_w13_chunk<2>(body, r, x_in, tk, mm, int(lane), ag, au);
        else                      sf4_w13_chunk_s<32>(body, r, x_in, tk, mm, int(lane), ag, au);
        for (int i = 0; i < mm; ++i) {
            const float g = simd_sum(ag[i]), u = simd_sum(au[i]);
            if (lane == 0) h_act[ulong(pid[i]) * 1152ul + uint(r)] = situ_act(g, u) * inv_sq;
        }
    }
}

// Superblock-coalesced 2-pair (4 rows)/SG paired2 S_K w2 decoder (ALL 32 lanes hit 1 contiguous SB -> 1.37x faster on M4!)
template <int F>
static inline void sk_w2_2pair_coalesced(
    device const uchar* body, uint dn_off, int rp0, device const float* h_act,
    thread const uint* pid, int mm, int lane,
    thread float* a0, thread float* a1, thread float* b0, thread float* b1) {
    constexpr int SB = sk_sb_bytes(F);
    const size_t pb = 9ul * (size_t)SB;
    device const uchar* pr0 = body + dn_off + (size_t)rp0 * pb;
    device const uchar* pr1 = pr0 + pb;
    const int g = lane >> 3, j = (g << 6) + ((lane & 7) << 3);

    // Superblocks 0..3 -> 100% row 0 (32-lane contiguous!)
    for (int sbi = 0; sbi < 4; ++sbi) {
        device const uchar* p0 = pr0 + (size_t)sbi * SB;
        device const uchar* p1 = pr1 + (size_t)sbi * SB;
        const float ef0 = float(as_type<half>(ld16(p0))) * (float(p0[2 + g]) * (1.0f / 255.0f));
        const float ef1 = float(as_type<half>(ld16(p1))) * (float(p1[2 + g]) * (1.0f / 255.0f));
        float4 w00, w01, w10, w11;
        sk_w8<F>(p0 + 6, j, w00, w01);
        sk_w8<F>(p1 + 6, j, w10, w11);
        const int col = sbi * 256 + j;
        for (int i = 0; i < mm; ++i) {
            device const float4* xp = (device const float4*)(h_act + ulong(pid[i]) * 1152ul + uint(col));
            const float4 x0 = xp[0], x1 = xp[1];
            a0[i] = fma(ef0, dot(w00, x0) + dot(w01, x1), a0[i]);
            b0[i] = fma(ef1, dot(w10, x0) + dot(w11, x1), b0[i]);
        }
    }
    // Superblock 4 -> split at lane 16 (lanes 0..15 -> row 0 [1024..1151], lanes 16..31 -> row 1 [0..127])
    {
        device const uchar* p0 = pr0 + 4ul * SB;
        device const uchar* p1 = pr1 + 4ul * SB;
        const float ef0 = float(as_type<half>(ld16(p0))) * (float(p0[2 + g]) * (1.0f / 255.0f));
        const float ef1 = float(as_type<half>(ld16(p1))) * (float(p1[2 + g]) * (1.0f / 255.0f));
        float4 w00, w01, w10, w11;
        sk_w8<F>(p0 + 6, j, w00, w01);
        sk_w8<F>(p1 + 6, j, w10, w11);
        const bool is_r1 = (lane >= 16);
        const int col = is_r1 ? ((lane - 16) << 3) : (1024 + (lane << 3));
        for (int i = 0; i < mm; ++i) {
            device const float4* xp = (device const float4*)(h_act + ulong(pid[i]) * 1152ul + uint(col));
            const float4 x0 = xp[0], x1 = xp[1];
            const float v0 = ef0 * (dot(w00, x0) + dot(w01, x1));
            const float v1 = ef1 * (dot(w10, x0) + dot(w11, x1));
            if (is_r1) { a1[i] += v0; b1[i] += v1; }
            else       { a0[i] += v0; b0[i] += v1; }
        }
    }
    // Superblocks 5..8 -> 100% row 1 (32-lane contiguous!)
    for (int sbi = 5; sbi < 9; ++sbi) {
        device const uchar* p0 = pr0 + (size_t)sbi * SB;
        device const uchar* p1 = pr1 + (size_t)sbi * SB;
        const float ef0 = float(as_type<half>(ld16(p0))) * (float(p0[2 + g]) * (1.0f / 255.0f));
        const float ef1 = float(as_type<half>(ld16(p1))) * (float(p1[2 + g]) * (1.0f / 255.0f));
        float4 w00, w01, w10, w11;
        sk_w8<F>(p0 + 6, j, w00, w01);
        sk_w8<F>(p1 + 6, j, w10, w11);
        const int col = (sbi - 5) * 256 + 128 + j;
        for (int i = 0; i < mm; ++i) {
            device const float4* xp = (device const float4*)(h_act + ulong(pid[i]) * 1152ul + uint(col));
            const float4 x0 = xp[0], x1 = xp[1];
            a1[i] = fma(ef0, dot(w00, x0) + dot(w01, x1), a1[i]);
            b1[i] = fma(ef1, dot(w10, x0) + dot(w11, x1), b1[i]);
        }
    }
}

// w2: 16 pairs (32 rows)/TG (grid.x=72, ind_off=5*4) -> 2 pairs/SG, 100% 32-lane superblock-coalesced S2_K/S3_K + SF4!
kernel void ink_moe_dn_sk23(
    device const uchar* sec4        [[buffer(0)]],
    device const InkExpertDev* ex   [[buffer(1)]],
    device const float* topk_w      [[buffer(2)]],
    device const int* uexp          [[buffer(3)]],
    device const int* uoff          [[buffer(4)]],
    device const int* ucnt          [[buffer(5)]],
    device const int* pair_list     [[buffer(6)]],
    device const uint* meta         [[buffer(7)]],
    device const float* h_act       [[buffer(8)]],
    device float* y_pairs           [[buffer(9)]],
    device const uchar* sec4_1      [[buffer(10)]],
    device const uchar* sec4_2      [[buffer(11)]],
    device const uchar* sec4_3      [[buffer(12)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int yy = int(tgp.y);
    if (yy >= int(meta[0])) return;
    const uint sg = tid >> 5, lane = tid & 31;
    const int rp0 = int(tgp.x) * 16 + int(sg) * 2;
    if (rp0 >= 1152) return;

    const int e = uexp[yy], off = uoff[yy], n = ucnt[yy];
    const InkExpertDev ed = ex[e];
    device const uchar* body = ink_sec4_ptr(ed.chunk_idx, sec4, sec4_1, sec4_2, sec4_3) + ed.body_off;

    if (ed.dn_code == 2 || ed.dn_code == 3) {
        if (n == 1) {
            const uint pid0 = uint(pair_list[off]);
            float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
            if (ed.dn_code == 2) sk_w2_2pair_coalesced<2>(body, ed.dn_off, rp0, h_act, &pid0, 1, int(lane), &a0, &a1, &b0, &b1);
            else                 sk_w2_2pair_coalesced<3>(body, ed.dn_off, rp0, h_act, &pid0, 1, int(lane), &a0, &a1, &b0, &b1);
            const float va0 = simd_sum(a0), va1 = simd_sum(a1), vb0 = simd_sum(b0), vb1 = simd_sum(b1);
            if (lane == 0) {
                const float rw = topk_w[pid0];
                device float* dst = y_pairs + ulong(pid0) * 2304ul + uint(2 * rp0);
                dst[0] = va0 * rw; dst[1] = va1 * rw; dst[2] = vb0 * rw; dst[3] = vb1 * rw;
            }
            return;
        }
        for (int t0 = 0; t0 < n; t0 += 2) {
            const int mm = min(2, n - t0);
            uint pid[2];
            for (int i = 0; i < mm; ++i) pid[i] = uint(pair_list[off + t0 + i]);
            float a0[2] = {0,0}, a1[2] = {0,0};
            float b0[2] = {0,0}, b1[2] = {0,0};
            if (ed.dn_code == 2) sk_w2_2pair_coalesced<2>(body, ed.dn_off, rp0, h_act, pid, mm, int(lane), a0, a1, b0, b1);
            else                 sk_w2_2pair_coalesced<3>(body, ed.dn_off, rp0, h_act, pid, mm, int(lane), a0, a1, b0, b1);
            for (int i = 0; i < mm; ++i) {
                const float va0 = simd_sum(a0[i]), va1 = simd_sum(a1[i]), vb0 = simd_sum(b0[i]), vb1 = simd_sum(b1[i]);
                if (lane == 0) {
                    const float rw = topk_w[pid[i]];
                    device float* dst = y_pairs + ulong(pid[i]) * 2304ul + uint(2 * rp0);
                    dst[0] = va0 * rw; dst[1] = va1 * rw; dst[2] = vb0 * rw; dst[3] = vb1 * rw;
                }
            }
        }
    } else {
        const uint hid = tid >> 4, lane16 = tid & 15u;
        const int rp = int(tgp.x) * 16 + int(hid);
        for (int t0 = 0; t0 < n; t0 += 4) {
            const int mm = min(4, n - t0);
            uint pid[4];
            for (int i = 0; i < mm; ++i) pid[i] = uint(pair_list[off + t0 + i]);
            float a0[4] = {0,0,0,0}, a1[4] = {0,0,0,0};
            sf4_w2_pair_s<16>(body, ed.dn_off, rp, h_act, pid, mm, int(lane16), a0, a1);
            for (int i = 0; i < mm; ++i) {
                const float v0 = moe_sum16(a0[i]), v1 = moe_sum16(a1[i]);
                if (lane16 == 0) {
                    const float rw = topk_w[pid[i]];
                    y_pairs[ulong(pid[i]) * 2304ul + uint(2 * rp)]     = v0 * rw;
                    y_pairs[ulong(pid[i]) * 2304ul + uint(2 * rp + 1)] = v1 * rw;
                }
            }
        }
    }
}

// ============================================================================
// 5. Grouped-Expert simdgroup_matrix 8x8 MoE GEMM (BM=16, BN=64, BK=64)
//    Indirect grid: (36, n_uniq, 1) -> 36 * 64 = 2304 rows, 256 threads (8 SGs)
//    - BK=64: 1 full 16-elem SF4 block (uint2 + 1 scale) per thread -> 2x cache-line BW, 2x fewer barriers!
//    - BM=16: zero wasted M-rows for P=256 (avg n=16), half the accumulators (2 vs 4) -> 2x occupancy!
//    - Epilogue fuses SITU(el[0]=gate, el[1]=up) directly in registers!
// ============================================================================

static inline void decode_sb_sf4_16(device const uchar* p_base, device const uchar* s_base, float outer,
                                    int row_bytes, int s_row_bytes, int gn, int k0, int b_idx, threadgroup half* dst) {
    const int blk = (k0 >> 4) + b_idx;
    const float sc = e4m3_to_f32(s_base[(size_t)gn * s_row_bytes + blk]) * outer;
    const uint2 w8 = *((device const uint2*)(p_base + (size_t)gn * row_bytes + blk * 8));
    *((threadgroup half4*)(dst + 0))  = half4(kE2M1[w8.x & 15u] * sc, kE2M1[(w8.x >> 4) & 15u] * sc,
                                              kE2M1[(w8.x >> 8) & 15u] * sc, kE2M1[(w8.x >> 12) & 15u] * sc);
    *((threadgroup half4*)(dst + 4))  = half4(kE2M1[(w8.x >> 16) & 15u] * sc, kE2M1[(w8.x >> 20) & 15u] * sc,
                                              kE2M1[(w8.x >> 24) & 15u] * sc, kE2M1[w8.x >> 28] * sc);
    *((threadgroup half4*)(dst + 8))  = half4(kE2M1[w8.y & 15u] * sc, kE2M1[(w8.y >> 4) & 15u] * sc,
                                              kE2M1[(w8.y >> 8) & 15u] * sc, kE2M1[(w8.y >> 12) & 15u] * sc);
    *((threadgroup half4*)(dst + 12)) = half4(kE2M1[(w8.y >> 16) & 15u] * sc, kE2M1[(w8.y >> 20) & 15u] * sc,
                                              kE2M1[(w8.y >> 24) & 15u] * sc, kE2M1[w8.y >> 28] * sc);
}

static inline void decode_sb_mx8_16(device const uchar* w_base, device const uchar* s_base,
                                    int row_bytes, int s_row_bytes, int gn, int k0, int b_idx, threadgroup half* dst) {
    const int col = k0 + b_idx * 16;
    const float sc = ue8m0_to_f32(s_base[(size_t)gn * s_row_bytes + (col >> 5)]);
    const uint4 ww = *((device const uint4*)(w_base + (size_t)gn * row_bytes + col));
    *((threadgroup half4*)(dst + 0))  = half4(e4m3_to_f32(ww.x & 255u) * sc, e4m3_to_f32((ww.x >> 8) & 255u) * sc,
                                              e4m3_to_f32((ww.x >> 16) & 255u) * sc, e4m3_to_f32(ww.x >> 24) * sc);
    *((threadgroup half4*)(dst + 4))  = half4(e4m3_to_f32(ww.y & 255u) * sc, e4m3_to_f32((ww.y >> 8) & 255u) * sc,
                                              e4m3_to_f32((ww.y >> 16) & 255u) * sc, e4m3_to_f32(ww.y >> 24) * sc);
    *((threadgroup half4*)(dst + 8))  = half4(e4m3_to_f32(ww.z & 255u) * sc, e4m3_to_f32((ww.z >> 8) & 255u) * sc,
                                              e4m3_to_f32((ww.z >> 16) & 255u) * sc, e4m3_to_f32(ww.z >> 24) * sc);
    *((threadgroup half4*)(dst + 12)) = half4(e4m3_to_f32(ww.w & 255u) * sc, e4m3_to_f32((ww.w >> 8) & 255u) * sc,
                                              e4m3_to_f32((ww.w >> 16) & 255u) * sc, e4m3_to_f32(ww.w >> 24) * sc);
}

static inline void decode_sb_sk_16(device const uchar* row_ptr, int code, int col, threadgroup half* dst) {
    const int SB = sk_sb_bytes(code);
    const int sbi = col >> 8, j = col & 255, g = j >> 6;
    device const uchar* blk = row_ptr + (size_t)sbi * SB;
    const float eff = float(as_type<half>(ld16(blk))) * (float(blk[2 + g]) * (1.0f / 255.0f));
    float4 w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
    if (code == 3)      { sk_w8<3>(blk + 6, j, w0, w1); sk_w8<3>(blk + 6, j + 8, w2, w3); }
    else if (code == 4) { sk_w8<4>(blk + 6, j, w0, w1); sk_w8<4>(blk + 6, j + 8, w2, w3); }
    else if (code == 2) { sk_w8<2>(blk + 6, j, w0, w1); sk_w8<2>(blk + 6, j + 8, w2, w3); }
    else if (code == 5) { sk_w8<5>(blk + 6, j, w0, w1); sk_w8<5>(blk + 6, j + 8, w2, w3); }
    else if (code == 6) { sk_w8<6>(blk + 6, j, w0, w1); sk_w8<6>(blk + 6, j + 8, w2, w3); }
    else if (code == 8) { sk_w8<8>(blk + 6, j, w0, w1); sk_w8<8>(blk + 6, j + 8, w2, w3); }
    *((threadgroup half4*)(dst + 0))  = half4(w0 * eff);
    *((threadgroup half4*)(dst + 4))  = half4(w1 * eff);
    *((threadgroup half4*)(dst + 8))  = half4(w2 * eff);
    *((threadgroup half4*)(dst + 12)) = half4(w3 * eff);
}

// Flattened Parallel (expert, m_tile) simdgroup_matrix w13 + fused SITU (SF4 specialized, BM=32 BN=64 BK=64, 12 KB SLM!)
kernel void ink_moe_gu_mm_sf4(
    device const uchar* sec4        [[buffer(0)]],
    device const InkExpertDev* ex   [[buffer(1)]],
    device const float* x_in        [[buffer(2)]],
    device const uint2* tiles       [[buffer(3)]],
    device const int* uoff_unused   [[buffer(4)]],
    device const int* ucnt_unused   [[buffer(5)]],
    device const int* pair_list     [[buffer(6)]],
    device const uint* meta         [[buffer(7)]],
    device float* h_act             [[buffer(8)]],
    device const uchar* sec4_1      [[buffer(9)]],
    device const uchar* sec4_2      [[buffer(10)]],
    device const uchar* sec4_3      [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    threadgroup int sh_pid[32];
    threadgroup int sh_tk[32];
    const int y = int(tgp.y);
    if (y >= int(meta[9])) return;
    const uint2 td = tiles[y];
    const int e = int(td.x >> 16), mm = int(td.x & 0xFFFFu), off = int(td.y);
    const int n0 = int(tgp.x) * 64;
    const InkExpertDev ed = ex[e];
    device const uchar* body = ink_sec4_ptr(ed.chunk_idx, sec4, sec4_1, sec4_2, sec4_3) + ed.body_off;
    device const float* hdr = (device const float*)body;
    const float outer = hdr[0] / hdr[1];
    device const uchar* p_base = body + 16;
    device const uchar* s_base = p_base + 2654208;
    const int sgm = int(sg >> 2), sgn = int(sg & 3u);
    const int br = int(tid >> 2), bi = int(tid & 3u);
    const int ar = int(tid >> 3), ac = int((tid & 7u) * 8u);
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;

    if (tid < 32) {
        const int p = (int(tid) < mm) ? pair_list[off + int(tid)] : 0;
        sh_pid[tid] = p; sh_tk[tid] = p >> 3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < 2304; k0 += 64) {
        if (ar < mm) {
            device const float4* xp = (device const float4*)(x_in + (size_t)sh_tk[ar] * 2304 + k0 + ac);
            *((threadgroup half4*)(sA + ar * 64 + ac + 0)) = half4(xp[0]);
            *((threadgroup half4*)(sA + ar * 64 + ac + 4)) = half4(xp[1]);
        } else if (ar < 16 || mm > 16) {
            *((threadgroup half4*)(sA + ar * 64 + ac + 0)) = half4(0.0h);
            *((threadgroup half4*)(sA + ar * 64 + ac + 4)) = half4(0.0h);
        }
        decode_sb_sf4_16(p_base, s_base, outer, 1152, 144, n0 + br, k0, bi, sB + br * 64 + bi * 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (mm > 16) {
            for (int kk = 0; kk < 8; ++kk) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sA + (sgm * 16 + 0) * 64 + kk * 8, 64);
                simdgroup_load(a1, sA + (sgm * 16 + 8) * 64 + kk * 8, 64);
                simdgroup_load(b0, sB + (sgn * 16 + 0) * 64 + kk * 8, 64, ulong2(0, 0), true);
                simdgroup_load(b1, sB + (sgn * 16 + 8) * 64 + kk * 8, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }
        } else {
            for (int kk = 0; kk < 8; ++kk) {
                simdgroup_half8x8 a0, b0, b1;
                simdgroup_load(a0, sA + (sgm * 8) * 64 + kk * 8, 64);
                simdgroup_load(b0, sB + (sgn * 16 + 0) * 64 + kk * 8, 64, ulong2(0, 0), true);
                simdgroup_load(b1, sB + (sgn * 16 + 8) * 64 + kk * 8, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int gn0 = n0 + sgn * 16 + int(fn);
    const int lm0 = (mm > 16 ? (sgm * 16) : (sgm * 8)) + int(fm);
    const int lm1 = sgm * 16 + 8 + int(fm);
    if (lm0 < mm) {
        const int pid_m = sh_pid[lm0];
        h_act[(size_t)pid_m * 1152 + (gn0 >> 1)]       = situ_act(acc00.thread_elements()[0], acc00.thread_elements()[1]);
        h_act[(size_t)pid_m * 1152 + ((gn0 + 8) >> 1)] = situ_act(acc01.thread_elements()[0], acc01.thread_elements()[1]);
    }
    if (mm > 16 && lm1 < mm) {
        const int pid_m = sh_pid[lm1];
        h_act[(size_t)pid_m * 1152 + (gn0 >> 1)]       = situ_act(acc10.thread_elements()[0], acc10.thread_elements()[1]);
        h_act[(size_t)pid_m * 1152 + ((gn0 + 8) >> 1)] = situ_act(acc11.thread_elements()[0], acc11.thread_elements()[1]);
    }
}

kernel void ink_moe_dn_mm_sf4(
    device const uchar* sec4        [[buffer(0)]],
    device const InkExpertDev* ex   [[buffer(1)]],
    device const float* topk_w      [[buffer(2)]],
    device const uint2* tiles       [[buffer(3)]],
    device const int* uoff_unused   [[buffer(4)]],
    device const int* ucnt_unused   [[buffer(5)]],
    device const int* pair_list     [[buffer(6)]],
    device const uint* meta         [[buffer(7)]],
    device const float* h_act       [[buffer(8)]],
    device float* y_pairs           [[buffer(9)]],
    device const uchar* sec4_1      [[buffer(10)]],
    device const uchar* sec4_2      [[buffer(11)]],
    device const uchar* sec4_3      [[buffer(12)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    threadgroup int sh_pid[32];
    threadgroup float sh_rw[32];
    const int yy = int(tgp.y);
    if (yy >= int(meta[9])) return;
    const uint2 td = tiles[yy];
    const int e = int(td.x >> 16), mm = int(td.x & 0xFFFFu), off = int(td.y);
    const int n0 = int(tgp.x) * 64;
    const InkExpertDev ed = ex[e];
    device const uchar* body = ink_sec4_ptr(ed.chunk_idx, sec4, sec4_1, sec4_2, sec4_3) + ed.body_off;
    device const float* hdr = (device const float*)body;
    const float outer = hdr[2] / hdr[3];
    device const uchar* p_base = body + ed.dn_off;
    device const uchar* s_base = p_base + 1327104;
    const int sgm = int(sg >> 2), sgn = int(sg & 3u);
    const int br = int(tid >> 2), bi = int(tid & 3u);
    const int ar = int(tid >> 3), ac = int((tid & 7u) * 8u);
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;

    if (tid < 32) {
        const int p = (int(tid) < mm) ? pair_list[off + int(tid)] : 0;
        sh_pid[tid] = p; sh_rw[tid] = (int(tid) < mm) ? topk_w[p] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < 1152; k0 += 64) {
        if (ar < mm) {
            device const float4* xp = (device const float4*)(h_act + (size_t)sh_pid[ar] * 1152 + k0 + ac);
            *((threadgroup half4*)(sA + ar * 64 + ac + 0)) = half4(xp[0]);
            *((threadgroup half4*)(sA + ar * 64 + ac + 4)) = half4(xp[1]);
        } else if (ar < 16 || mm > 16) {
            *((threadgroup half4*)(sA + ar * 64 + ac + 0)) = half4(0.0h);
            *((threadgroup half4*)(sA + ar * 64 + ac + 4)) = half4(0.0h);
        }
        decode_sb_sf4_16(p_base, s_base, outer, 576, 72, n0 + br, k0, bi, sB + br * 64 + bi * 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (mm > 16) {
            for (int kk = 0; kk < 8; ++kk) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sA + (sgm * 16 + 0) * 64 + kk * 8, 64);
                simdgroup_load(a1, sA + (sgm * 16 + 8) * 64 + kk * 8, 64);
                simdgroup_load(b0, sB + (sgn * 16 + 0) * 64 + kk * 8, 64, ulong2(0, 0), true);
                simdgroup_load(b1, sB + (sgn * 16 + 8) * 64 + kk * 8, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }
        } else {
            for (int kk = 0; kk < 8; ++kk) {
                simdgroup_half8x8 a0, b0, b1;
                simdgroup_load(a0, sA + (sgm * 8) * 64 + kk * 8, 64);
                simdgroup_load(b0, sB + (sgn * 16 + 0) * 64 + kk * 8, 64, ulong2(0, 0), true);
                simdgroup_load(b1, sB + (sgn * 16 + 8) * 64 + kk * 8, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int gn0 = n0 + sgn * 16 + int(fn);
    const int lm0 = (mm > 16 ? (sgm * 16) : (sgm * 8)) + int(fm);
    const int lm1 = sgm * 16 + 8 + int(fm);
    if (lm0 < mm) {
        const int pid_m = sh_pid[lm0]; const float rw = sh_rw[lm0];
        y_pairs[(size_t)pid_m * 2304 + gn0]     = acc00.thread_elements()[0] * rw;
        y_pairs[(size_t)pid_m * 2304 + gn0 + 1] = acc00.thread_elements()[1] * rw;
        y_pairs[(size_t)pid_m * 2304 + gn0 + 8] = acc01.thread_elements()[0] * rw;
        y_pairs[(size_t)pid_m * 2304 + gn0 + 9] = acc01.thread_elements()[1] * rw;
    }
    if (mm > 16 && lm1 < mm) {
        const int pid_m = sh_pid[lm1]; const float rw = sh_rw[lm1];
        y_pairs[(size_t)pid_m * 2304 + gn0]     = acc10.thread_elements()[0] * rw;
        y_pairs[(size_t)pid_m * 2304 + gn0 + 1] = acc10.thread_elements()[1] * rw;
        y_pairs[(size_t)pid_m * 2304 + gn0 + 8] = acc11.thread_elements()[0] * rw;
        y_pairs[(size_t)pid_m * 2304 + gn0 + 9] = acc11.thread_elements()[1] * rw;
    }
}

// Flattened Parallel (expert, m_tile) simdgroup_matrix w13 + fused SITU (MX8 specialized, BM=32 BN=64 BK=64!)
kernel void ink_moe_gu_mm_mx8(
    device const uchar* sec4        [[buffer(0)]],
    device const InkExpertDev* ex   [[buffer(1)]],
    device const float* x_in        [[buffer(2)]],
    device const uint2* tiles       [[buffer(3)]],
    device const int* uoff_unused   [[buffer(4)]],
    device const int* ucnt_unused   [[buffer(5)]],
    device const int* pair_list     [[buffer(6)]],
    device const uint* meta         [[buffer(7)]],
    device float* h_act             [[buffer(8)]],
    device const uchar* sec4_1      [[buffer(9)]],
    device const uchar* sec4_2      [[buffer(10)]],
    device const uchar* sec4_3      [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    threadgroup int sh_pid[32];
    threadgroup int sh_tk[32];
    const int y = int(tgp.y);
    if (y >= int(meta[9])) return;
    const uint2 td = tiles[y];
    const int e = int(td.x >> 16), mm = int(td.x & 0xFFFFu), off = int(td.y);
    const int n0 = int(tgp.x) * 64;
    const InkExpertDev ed = ex[e];
    device const uchar* body = ink_sec4_ptr(ed.chunk_idx, sec4, sec4_1, sec4_2, sec4_3) + ed.body_off;
    device const uchar* s_base = body + 5308416;
    const int sgm = int(sg >> 2), sgn = int(sg & 3u);
    const int br = int(tid >> 2), bi = int(tid & 3u);
    const int ar = int(tid >> 3), ac = int((tid & 7u) * 8u);
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;

    if (tid < 32) {
        const int p = (int(tid) < mm) ? pair_list[off + int(tid)] : 0;
        sh_pid[tid] = p; sh_tk[tid] = p >> 3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < 2304; k0 += 64) {
        if (ar < mm) {
            device const float4* xp = (device const float4*)(x_in + (size_t)sh_tk[ar] * 2304 + k0 + ac);
            *((threadgroup half4*)(sA + ar * 64 + ac + 0)) = half4(xp[0]);
            *((threadgroup half4*)(sA + ar * 64 + ac + 4)) = half4(xp[1]);
        } else if (ar < 16 || mm > 16) {
            *((threadgroup half4*)(sA + ar * 64 + ac + 0)) = half4(0.0h);
            *((threadgroup half4*)(sA + ar * 64 + ac + 4)) = half4(0.0h);
        }
        decode_sb_mx8_16(body, s_base, 2304, 72, n0 + br, k0, bi, sB + br * 64 + bi * 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (mm > 16) {
            for (int kk = 0; kk < 8; ++kk) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sA + (sgm * 16 + 0) * 64 + kk * 8, 64);
                simdgroup_load(a1, sA + (sgm * 16 + 8) * 64 + kk * 8, 64);
                simdgroup_load(b0, sB + (sgn * 16 + 0) * 64 + kk * 8, 64, ulong2(0, 0), true);
                simdgroup_load(b1, sB + (sgn * 16 + 8) * 64 + kk * 8, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }
        } else {
            for (int kk = 0; kk < 8; ++kk) {
                simdgroup_half8x8 a0, b0, b1;
                simdgroup_load(a0, sA + (sgm * 8) * 64 + kk * 8, 64);
                simdgroup_load(b0, sB + (sgn * 16 + 0) * 64 + kk * 8, 64, ulong2(0, 0), true);
                simdgroup_load(b1, sB + (sgn * 16 + 8) * 64 + kk * 8, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int gn0 = n0 + sgn * 16 + int(fn);
    const int lm0 = (mm > 16 ? (sgm * 16) : (sgm * 8)) + int(fm);
    const int lm1 = sgm * 16 + 8 + int(fm);
    if (lm0 < mm) {
        const int pid_m = sh_pid[lm0];
        h_act[(size_t)pid_m * 1152 + (gn0 >> 1)]       = situ_act(acc00.thread_elements()[0], acc00.thread_elements()[1]);
        h_act[(size_t)pid_m * 1152 + ((gn0 + 8) >> 1)] = situ_act(acc01.thread_elements()[0], acc01.thread_elements()[1]);
    }
    if (mm > 16 && lm1 < mm) {
        const int pid_m = sh_pid[lm1];
        h_act[(size_t)pid_m * 1152 + (gn0 >> 1)]       = situ_act(acc10.thread_elements()[0], acc10.thread_elements()[1]);
        h_act[(size_t)pid_m * 1152 + ((gn0 + 8) >> 1)] = situ_act(acc11.thread_elements()[0], acc11.thread_elements()[1]);
    }
}

kernel void ink_moe_dn_mm_mx8(
    device const uchar* sec4        [[buffer(0)]],
    device const InkExpertDev* ex   [[buffer(1)]],
    device const float* topk_w      [[buffer(2)]],
    device const uint2* tiles       [[buffer(3)]],
    device const int* uoff_unused   [[buffer(4)]],
    device const int* ucnt_unused   [[buffer(5)]],
    device const int* pair_list     [[buffer(6)]],
    device const uint* meta         [[buffer(7)]],
    device const float* h_act       [[buffer(8)]],
    device float* y_pairs           [[buffer(9)]],
    device const uchar* sec4_1      [[buffer(10)]],
    device const uchar* sec4_2      [[buffer(11)]],
    device const uchar* sec4_3      [[buffer(12)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    threadgroup int sh_pid[32];
    threadgroup float sh_rw[32];
    const int yy = int(tgp.y);
    if (yy >= int(meta[9])) return;
    const uint2 td = tiles[yy];
    const int e = int(td.x >> 16), mm = int(td.x & 0xFFFFu), off = int(td.y);
    const int n0 = int(tgp.x) * 64;
    const InkExpertDev ed = ex[e];
    device const uchar* w_base = ink_sec4_ptr(ed.chunk_idx, sec4, sec4_1, sec4_2, sec4_3) + ed.body_off + ed.dn_off;
    device const uchar* s_base = w_base + 2654208;
    const int sgm = int(sg >> 2), sgn = int(sg & 3u);
    const int br = int(tid >> 2), bi = int(tid & 3u);
    const int ar = int(tid >> 3), ac = int((tid & 7u) * 8u);
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;

    if (tid < 32) {
        const int p = (int(tid) < mm) ? pair_list[off + int(tid)] : 0;
        sh_pid[tid] = p; sh_rw[tid] = (int(tid) < mm) ? topk_w[p] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < 1152; k0 += 64) {
        if (ar < mm) {
            device const float4* xp = (device const float4*)(h_act + (size_t)sh_pid[ar] * 1152 + k0 + ac);
            *((threadgroup half4*)(sA + ar * 64 + ac + 0)) = half4(xp[0]);
            *((threadgroup half4*)(sA + ar * 64 + ac + 4)) = half4(xp[1]);
        } else if (ar < 16 || mm > 16) {
            *((threadgroup half4*)(sA + ar * 64 + ac + 0)) = half4(0.0h);
            *((threadgroup half4*)(sA + ar * 64 + ac + 4)) = half4(0.0h);
        }
        decode_sb_mx8_16(w_base, s_base, 1152, 36, n0 + br, k0, bi, sB + br * 64 + bi * 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (mm > 16) {
            for (int kk = 0; kk < 8; ++kk) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sA + (sgm * 16 + 0) * 64 + kk * 8, 64);
                simdgroup_load(a1, sA + (sgm * 16 + 8) * 64 + kk * 8, 64);
                simdgroup_load(b0, sB + (sgn * 16 + 0) * 64 + kk * 8, 64, ulong2(0, 0), true);
                simdgroup_load(b1, sB + (sgn * 16 + 8) * 64 + kk * 8, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }
        } else {
            for (int kk = 0; kk < 8; ++kk) {
                simdgroup_half8x8 a0, b0, b1;
                simdgroup_load(a0, sA + (sgm * 8) * 64 + kk * 8, 64);
                simdgroup_load(b0, sB + (sgn * 16 + 0) * 64 + kk * 8, 64, ulong2(0, 0), true);
                simdgroup_load(b1, sB + (sgn * 16 + 8) * 64 + kk * 8, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int gn0 = n0 + sgn * 16 + int(fn);
    const int lm0 = (mm > 16 ? (sgm * 16) : (sgm * 8)) + int(fm);
    const int lm1 = sgm * 16 + 8 + int(fm);
    if (lm0 < mm) {
        const int pid_m = sh_pid[lm0]; const float rw = sh_rw[lm0];
        y_pairs[(size_t)pid_m * 2304 + gn0]     = acc00.thread_elements()[0] * rw;
        y_pairs[(size_t)pid_m * 2304 + gn0 + 1] = acc00.thread_elements()[1] * rw;
        y_pairs[(size_t)pid_m * 2304 + gn0 + 8] = acc01.thread_elements()[0] * rw;
        y_pairs[(size_t)pid_m * 2304 + gn0 + 9] = acc01.thread_elements()[1] * rw;
    }
    if (mm > 16 && lm1 < mm) {
        const int pid_m = sh_pid[lm1]; const float rw = sh_rw[lm1];
        y_pairs[(size_t)pid_m * 2304 + gn0]     = acc10.thread_elements()[0] * rw;
        y_pairs[(size_t)pid_m * 2304 + gn0 + 1] = acc10.thread_elements()[1] * rw;
        y_pairs[(size_t)pid_m * 2304 + gn0 + 8] = acc11.thread_elements()[0] * rw;
        y_pairs[(size_t)pid_m * 2304 + gn0 + 9] = acc11.thread_elements()[1] * rw;
    }
}

// Flattened Parallel (expert, m_tile) simdgroup_matrix w13 + fused SITU (General: SF4 + MX8 + S2_K..S8_K, BM=32 BN=64 BK=64!)
kernel void ink_moe_gu_mm_gen(
    device const uchar* sec4        [[buffer(0)]],
    device const InkExpertDev* ex   [[buffer(1)]],
    device const float* x_in        [[buffer(2)]],
    device const uint2* tiles       [[buffer(3)]],
    device const int* uoff_unused   [[buffer(4)]],
    device const int* ucnt_unused   [[buffer(5)]],
    device const int* pair_list     [[buffer(6)]],
    device const uint* meta         [[buffer(7)]],
    device float* h_act             [[buffer(8)]],
    device const uchar* sec4_1      [[buffer(9)]],
    device const uchar* sec4_2      [[buffer(10)]],
    device const uchar* sec4_3      [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    threadgroup int sh_pid[32];
    threadgroup int sh_tk[32];
    const int y = int(tgp.y);
    if (y >= int(meta[9])) return;
    const uint2 td = tiles[y];
    const int e = int(td.x >> 16), mm = int(td.x & 0xFFFFu), off = int(td.y);
    const int n0 = int(tgp.x) * 64;
    const InkExpertDev ed = ex[e];
    device const uchar* body = ink_sec4_ptr(ed.chunk_idx, sec4, sec4_1, sec4_2, sec4_3) + ed.body_off;
    const int gcode = int(ed.gu_code);
    const bool is_sk_dn = (ed.dn_code != 15 && ed.dn_code != 16 && ed.dn_code != 20);
    const float sf4_outer = (gcode == 15) ? (((device const float*)body)[0] / ((device const float*)body)[1]) : 0.0f;
    const size_t sk_rowb = (gcode != 15 && gcode != 16 && gcode != 20) ? (9ul * size_t(sk_sb_bytes(gcode))) : 0ul;
    const uint gguf_t = (gcode == 20) ? ((device const InkGgufExpertHeader*)body)->gu_type : 0u;
    const size_t gguf_rb = (gcode == 20) ? gguf_row_bytes_m(gguf_t, 2304) : 0ul;
    const uint gguf_fl = (gcode == 20) ? ((device const InkGgufExpertHeader*)body)->flags : 0u;
    const float gguf_gs = (gcode == 20) ? ((device const InkGgufExpertHeader*)body)->gate_scale : 1.0f;
    const float gguf_us = (gcode == 20) ? ((device const InkGgufExpertHeader*)body)->up_scale : 1.0f;
    const int sgm = int(sg >> 2), sgn = int(sg & 3u);
    const int br = int(tid >> 2), bi = int(tid & 3u);
    const int ar = int(tid >> 3), ac = int((tid & 7u) * 8u);
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;

    if (tid < 32) {
        const int p = (int(tid) < mm) ? pair_list[off + int(tid)] : 0;
        sh_pid[tid] = p; sh_tk[tid] = p >> 3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < 2304; k0 += 64) {
        if (ar < mm) {
            device const float4* xp = (device const float4*)(x_in + (size_t)sh_tk[ar] * 2304 + k0 + ac);
            *((threadgroup half4*)(sA + ar * 64 + ac + 0)) = half4(xp[0]);
            *((threadgroup half4*)(sA + ar * 64 + ac + 4)) = half4(xp[1]);
        } else if (ar < 16 || mm > 16) {
            *((threadgroup half4*)(sA + ar * 64 + ac + 0)) = half4(0.0h);
            *((threadgroup half4*)(sA + ar * 64 + ac + 4)) = half4(0.0h);
        }
        if (gcode == 15) {
            decode_sb_sf4_16(body + 16, body + 16 + 2654208, sf4_outer, 1152, 144, n0 + br, k0, bi, sB + br * 64 + bi * 16);
        } else if (gcode == 16) {
            decode_sb_mx8_16(body, body + 5308416, 2304, 72, n0 + br, k0, bi, sB + br * 64 + bi * 16);
        } else if (gcode == 20) {
            const int gn = n0 + br;
            const int src_row = (gguf_fl & 1u) ? gn : (((gn & 1) ? 1152 : 0) + (gn >> 1));
            const float sc = (gn & 1) ? gguf_us : gguf_gs;
            decode_sb_gguf_16(body + 32 + (size_t)src_row * gguf_rb, gguf_t, sc, k0 + bi * 16, sB + br * 64 + bi * 16);
        } else {
            device const uchar* rp = body + 2304 + (size_t)(n0 + br) * sk_rowb;
            decode_sb_sk_16(rp, gcode, k0 + bi * 16, sB + br * 64 + bi * 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (mm > 16) {
            for (int kk = 0; kk < 8; ++kk) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sA + (sgm * 16 + 0) * 64 + kk * 8, 64);
                simdgroup_load(a1, sA + (sgm * 16 + 8) * 64 + kk * 8, 64);
                simdgroup_load(b0, sB + (sgn * 16 + 0) * 64 + kk * 8, 64, ulong2(0, 0), true);
                simdgroup_load(b1, sB + (sgn * 16 + 8) * 64 + kk * 8, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }
        } else {
            for (int kk = 0; kk < 8; ++kk) {
                simdgroup_half8x8 a0, b0, b1;
                simdgroup_load(a0, sA + (sgm * 8) * 64 + kk * 8, 64);
                simdgroup_load(b0, sB + (sgn * 16 + 0) * 64 + kk * 8, 64, ulong2(0, 0), true);
                simdgroup_load(b1, sB + (sgn * 16 + 8) * 64 + kk * 8, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int r0 = (n0 + sgn * 16 + int(fn)) >> 1;
    const int r1 = r0 + 4;
    const float isq0 = is_sk_dn ? (1.0f / float(as_type<half>(ld16(body + 2 * r0)))) : 1.0f;
    const float isq1 = is_sk_dn ? (1.0f / float(as_type<half>(ld16(body + 2 * r1)))) : 1.0f;
    const int lm0 = (mm > 16 ? (sgm * 16) : (sgm * 8)) + int(fm);
    const int lm1 = sgm * 16 + 8 + int(fm);
    if (lm0 < mm) {
        const int pid_m = sh_pid[lm0];
        h_act[(size_t)pid_m * 1152 + r0] = situ_act(acc00.thread_elements()[0], acc00.thread_elements()[1]) * isq0;
        h_act[(size_t)pid_m * 1152 + r1] = situ_act(acc01.thread_elements()[0], acc01.thread_elements()[1]) * isq1;
    }
    if (mm > 16 && lm1 < mm) {
        const int pid_m = sh_pid[lm1];
        h_act[(size_t)pid_m * 1152 + r0] = situ_act(acc10.thread_elements()[0], acc10.thread_elements()[1]) * isq0;
        h_act[(size_t)pid_m * 1152 + r1] = situ_act(acc11.thread_elements()[0], acc11.thread_elements()[1]) * isq1;
    }
}

// Flattened Parallel (expert, m_tile) simdgroup_matrix w2 (General: SF4 + MX8 + Paired-2-Row S2_K..S8_K, BM=32 BN=64 BK=64!)
kernel void ink_moe_dn_mm_gen(
    device const uchar* sec4        [[buffer(0)]],
    device const InkExpertDev* ex   [[buffer(1)]],
    device const float* topk_w      [[buffer(2)]],
    device const uint2* tiles       [[buffer(3)]],
    device const int* uoff_unused   [[buffer(4)]],
    device const int* ucnt_unused   [[buffer(5)]],
    device const int* pair_list     [[buffer(6)]],
    device const uint* meta         [[buffer(7)]],
    device const float* h_act       [[buffer(8)]],
    device float* y_pairs           [[buffer(9)]],
    device const uchar* sec4_1      [[buffer(10)]],
    device const uchar* sec4_2      [[buffer(11)]],
    device const uchar* sec4_3      [[buffer(12)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    threadgroup int sh_pid[32];
    threadgroup float sh_rw[32];
    const int yy = int(tgp.y);
    if (yy >= int(meta[9])) return;
    const uint2 td = tiles[yy];
    const int e = int(td.x >> 16), mm = int(td.x & 0xFFFFu), off = int(td.y);
    const int n0 = int(tgp.x) * 64;
    const InkExpertDev ed = ex[e];
    device const uchar* body = ink_sec4_ptr(ed.chunk_idx, sec4, sec4_1, sec4_2, sec4_3) + ed.body_off;
    const int dcode = int(ed.dn_code);
    const float sf4_outer = (dcode == 15) ? (((device const float*)body)[2] / ((device const float*)body)[3]) : 0.0f;
    const size_t sk_pairb = (dcode != 15 && dcode != 16 && dcode != 20) ? (9ul * size_t(sk_sb_bytes(dcode))) : 0ul;
    const uint gguf_t = (dcode == 20) ? ((device const InkGgufExpertHeader*)body)->dn_type : 0u;
    const size_t gguf_rb = (dcode == 20) ? gguf_row_bytes_m(gguf_t, 1152) : 0ul;
    const float gguf_ds = (dcode == 20) ? ((device const InkGgufExpertHeader*)body)->dn_scale : 1.0f;
    const int sgm = int(sg >> 2), sgn = int(sg & 3u);
    const int br = int(tid >> 2), bi = int(tid & 3u);
    const int ar = int(tid >> 3), ac = int((tid & 7u) * 8u);
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;

    if (tid < 32) {
        const int p = (int(tid) < mm) ? pair_list[off + int(tid)] : 0;
        sh_pid[tid] = p; sh_rw[tid] = (int(tid) < mm) ? topk_w[p] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < 1152; k0 += 64) {
        if (ar < mm) {
            device const float4* xp = (device const float4*)(h_act + (size_t)sh_pid[ar] * 1152 + k0 + ac);
            *((threadgroup half4*)(sA + ar * 64 + ac + 0)) = half4(xp[0]);
            *((threadgroup half4*)(sA + ar * 64 + ac + 4)) = half4(xp[1]);
        } else if (ar < 16 || mm > 16) {
            *((threadgroup half4*)(sA + ar * 64 + ac + 0)) = half4(0.0h);
            *((threadgroup half4*)(sA + ar * 64 + ac + 4)) = half4(0.0h);
        }
        const int gn = n0 + br;
        if (dcode == 15) {
            decode_sb_sf4_16(body + ed.dn_off, body + ed.dn_off + 1327104, sf4_outer, 576, 72, gn, k0, bi, sB + br * 64 + bi * 16);
        } else if (dcode == 16) {
            decode_sb_mx8_16(body + ed.dn_off, body + ed.dn_off + 2654208, 1152, 36, gn, k0, bi, sB + br * 64 + bi * 16);
        } else if (dcode == 20) {
            decode_sb_gguf_16(body + ed.dn_off + (size_t)gn * gguf_rb, gguf_t, gguf_ds, k0 + bi * 16, sB + br * 64 + bi * 16);
        } else {
            const int rp = gn >> 1;
            const int col_p = ((gn & 1) ? 1152 : 0) + k0 + bi * 16;
            device const uchar* pr = body + ed.dn_off + (size_t)rp * sk_pairb;
            decode_sb_sk_16(pr, dcode, col_p, sB + br * 64 + bi * 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (mm > 16) {
            for (int kk = 0; kk < 8; ++kk) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sA + (sgm * 16 + 0) * 64 + kk * 8, 64);
                simdgroup_load(a1, sA + (sgm * 16 + 8) * 64 + kk * 8, 64);
                simdgroup_load(b0, sB + (sgn * 16 + 0) * 64 + kk * 8, 64, ulong2(0, 0), true);
                simdgroup_load(b1, sB + (sgn * 16 + 8) * 64 + kk * 8, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }
        } else {
            for (int kk = 0; kk < 8; ++kk) {
                simdgroup_half8x8 a0, b0, b1;
                simdgroup_load(a0, sA + (sgm * 8) * 64 + kk * 8, 64);
                simdgroup_load(b0, sB + (sgn * 16 + 0) * 64 + kk * 8, 64, ulong2(0, 0), true);
                simdgroup_load(b1, sB + (sgn * 16 + 8) * 64 + kk * 8, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int gn0 = n0 + sgn * 16 + int(fn);
    const int lm0 = (mm > 16 ? (sgm * 16) : (sgm * 8)) + int(fm);
    const int lm1 = sgm * 16 + 8 + int(fm);
    if (lm0 < mm) {
        const int pid_m = sh_pid[lm0]; const float rw = sh_rw[lm0];
        y_pairs[(size_t)pid_m * 2304 + gn0]     = acc00.thread_elements()[0] * rw;
        y_pairs[(size_t)pid_m * 2304 + gn0 + 1] = acc00.thread_elements()[1] * rw;
        y_pairs[(size_t)pid_m * 2304 + gn0 + 8] = acc01.thread_elements()[0] * rw;
        y_pairs[(size_t)pid_m * 2304 + gn0 + 9] = acc01.thread_elements()[1] * rw;
    }
    if (mm > 16 && lm1 < mm) {
        const int pid_m = sh_pid[lm1]; const float rw = sh_rw[lm1];
        y_pairs[(size_t)pid_m * 2304 + gn0]     = acc10.thread_elements()[0] * rw;
        y_pairs[(size_t)pid_m * 2304 + gn0 + 1] = acc10.thread_elements()[1] * rw;
        y_pairs[(size_t)pid_m * 2304 + gn0 + 8] = acc11.thread_elements()[0] * rw;
        y_pairs[(size_t)pid_m * 2304 + gn0 + 9] = acc11.thread_elements()[1] * rw;
    }
}


// --- FUSED unembed GEMM + top-128 candidates (S6_K, mm8 simdgroup_matrix, M <= 8 rows) ----------
// One DRAM pass over the unembed weight serves ALL M rows; the [M, N] logits are never materialized
// (no b_logits write, no softcap sweep, no second read for selection). Each threadgroup owns a 64-column
// tile, accumulates the tile's up-to-64 keys per row, pads to 128 and bitonic-sorts them exactly, and
// writes the tile's sorted top-128; the existing ink_topk_merge tree then yields the exact global top-128
// per row (same keys, same tie order as the slice kernels - bit-identical output).
// Softcap exactness: capping is monotonic, so selecting on raw logits and capping the 128 survivors is
// bit-identical to capping everything first.
static inline ulong tk_key_of(float v, int idx) {
    if (v != v) return 0ul;
    if (v == 0.0f) v = as_type<float>(0u);
    uint b = as_type<uint>(v);
    b ^= (b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return ((ulong)b << 32) | (ulong)(0xFFFFFFFFu - (uint)idx);
}

kernel void ink_unembed_topk_sk6_mm8(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device ulong* partial  [[buffer(2)]],   // [M][n_tiles][128] keys, per tile sorted desc
    constant int& N       [[buffer(3)]],
    constant int& K       [[buffer(4)]],
    constant int& M       [[buffer(5)]],
    constant int& row0    [[buffer(6)]],
    device int* fin       [[buffer(7)]],   // [M] per-row finite flag (host init 1); 0 iff a checked (g%67==0) logit is non-finite
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half sA[8 * 32];
    threadgroup half sB[64 * 32];
    // candidate arena per row: 64 accumulated keys padded to 128, bitonic-sorted in place.
    // row r lives in slice r of the arena; the sort reads one row per warp.
    threadgroup ulong s_cand[8][128];
    for (uint i = tid; i < 8u * 128u; i += 256u) s_cand[i >> 7][i & 127] = 0ul;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int n0 = int(tg) * 64;
    if (n0 >= N) return;
    constexpr int SB = 198;
    const size_t rowb = (size_t)(K >> 8) * SB;
    const int br = int(tid >> 2), bc = int((tid & 3u) * 8u);
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int k0 = 0; k0 < K; k0 += 32) {
        const int ar = int(tid >> 5), ac = int(tid & 31u);
        sA[tid] = (ar < M && k0 + ac < K) ? half(X[(size_t)ar * K + k0 + ac]) : half(0.0h);
        const int gn = n0 + br;
        if (gn < N) {
            const int col = k0 + bc;
            const int sbi = col >> 8, j = col & 255, g = j >> 6;
            device const uchar* blk = W + (size_t)gn * rowb + (size_t)sbi * SB;
            const float eff = float(as_type<half>(ld16(blk))) * (float(blk[2 + g]) * (1.0f / 255.0f));
            float4 w0, w1;
            sk_w8<6>(blk + 6, j, w0, w1);
            *((threadgroup half4*)(sB + br * 32 + bc + 0)) = half4(w0 * eff);
            *((threadgroup half4*)(sB + br * 32 + bc + 4)) = half4(w1 * eff);
        } else {
            *((threadgroup half4*)(sB + br * 32 + bc + 0)) = half4(0.0h);
            *((threadgroup half4*)(sB + br * 32 + bc + 4)) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 4; ++kk) {
            simdgroup_half8x8 a0, b0;
            simdgroup_load(a0, sA + kk * 8, 32);
            simdgroup_load(b0, sB + (int(sg) * 8) * 32 + kk * 8, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a0, b0, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // ownership (same extraction layout as ink_linear_sk6_mm8): row gm, tile columns gn_base / gn_base+1
    const uint qid = lane >> 2;
    const int gm = int((qid & 4u) + ((lane >> 1) & 3u));
    const int gn_base = int(sg) * 8 + int((qid & 2u) * 2u + (lane & 1u) * 2u);
    if (gm < M && (n0 + gn_base) < N) s_cand[gm][gn_base] = tk_key_of(acc.thread_elements()[0], n0 + gn_base);
    if (gm < M && (n0 + gn_base + 1) < N) s_cand[gm][gn_base + 1] = tk_key_of(acc.thread_elements()[1], n0 + gn_base + 1);
    // #879: the host's every-67th-logit finite check runs in-kernel here - this fused path never
    // materializes logits, so without it cand.finite reads a stale buffer (spurious "nonfinite").
    if (gm < M && (n0 + gn_base) < N && (n0 + gn_base) % 67 == 0) {
        const float v = acc.thread_elements()[0];
        if (!(v == v && abs(v) != INFINITY))
            atomic_fetch_and_explicit((device atomic_int*)&fin[row0 + gm], 0, memory_order_relaxed);
    }
    if (gm < M && (n0 + gn_base + 1) < N && (n0 + gn_base + 1) % 67 == 0) {
        const float v = acc.thread_elements()[1];
        if (!(v == v && abs(v) != INFINITY))
            atomic_fetch_and_explicit((device atomic_int*)&fin[row0 + gm], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // bitonic sort 128 keys in each row. warp w handles row (w & 7) but every warp must hit every barrier:
    // rows beyond M sort zeros, harmless. 8 warps x 32 lanes cover the 8 rows exactly.
    const int row = int(tid >> 5);
    for (int k = 2; k <= 128; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int e = int(lane); e < 128; e += 32) {
                const int ixj = e ^ j;
                if (ixj > e) {
                    const ulong x = s_cand[row][e], y = s_cand[row][ixj];
                    const bool desc = ((e & k) == 0);
                    if (desc ? (x < y) : (x > y)) { s_cand[row][e] = y; s_cand[row][ixj] = x; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const int n_tiles = (N + 63) / 64;
    if (row < M) {
        device ulong* o = partial + ((size_t)(row0 + row) * n_tiles + int(tg)) * 128;
        for (int i = int(lane); i < 128; i += 32) o[i] = s_cand[row][i];
    }
}

// merge pass for the fused unembed+topk partial keys: `lists` sorted 128-lists per row, contiguous in
// blocks of `in_stride` keys per row, reduce `take` consecutive lists into one sorted 128-list per group.
// input layout [row][list][128] contiguous; output layout [row][group][128]. zero keys pad exactly.
kernel void ink_unembed_topk_merge(
    device const ulong* in   [[buffer(0)]],
    device ulong* out        [[buffer(1)]],
    constant int& lists      [[buffer(2)]],
    constant int& take       [[buffer(3)]],
    constant int& groups     [[buffer(4)]],
    uint2 tg2 [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const uint g = tg2.x, row = tg2.y;
    threadgroup ulong s_key[2048];
    device const ulong* base = in + (size_t)row * (uint)lists * 128u + (size_t)g * (uint)take * 128u;
    const int lim = min((int)(g + 1u) * take, lists) - (int)g * take;
    const uint n = (uint)max(0, lim) * 128u;
    for (uint i = tid; i < 2048u; i += 256u) s_key[i] = (i < n) ? base[i] : 0ul;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = 2; k <= 2048; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (uint i = tid; i < 2048u; i += 256u) {
                const uint ixj = i ^ (uint)j;
                if (ixj > i) {
                    const ulong x = s_key[i], y = s_key[ixj];
                    const bool desc = ((i & (uint)k) == 0u);
                    if (desc ? (x < y) : (x > y)) { s_key[i] = y; s_key[ixj] = x; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    device ulong* o = out + ((size_t)row * (uint)groups + g) * 128u;
    for (uint i = tid; i < 128u; i += 256u) o[i] = s_key[i];
}

// ============================================================================
// x-quant cache kernels (design/xquant-cache-architecture.md, 2026-12-14)
// Activation int8 row-quantization + I4G64S xq8p fused attention projections.
// Contract: X/XQ/QS are dense row-major [n_rows, 2304]; row r of X is quantized
// into row r of XQ with scale QS[r]. The SAME XQ/QS rows serve every projection
// that reads the slot — quantization cost amortizes across 6-8 projections.
// ============================================================================

// Rowwise symmetric int8 quantizer: one threadgroup per row (grid = n_rows).
// qs = max(amax/127, 1e-12); xq[c] = clamp(round(x[c]/qs), -127, 127).
kernel void ink_xquant_rows(
    device const float* X  [[buffer(0)]],
    device char* XQ        [[buffer(1)]],
    device float* QS       [[buffer(2)]],
    constant int& K        [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tcount [[threads_per_threadgroup]]) {
    device const float* xr = X + (size_t)row * (uint)K;
    device char* xqr = XQ + (size_t)row * (uint)K;
    threadgroup float red[32];
    float am = 0.0f;
    for (int c = int(tid); c < K; c += int(tcount)) am = max(am, abs(xr[c]));
    am = simd_max(am);
    if ((tid & 31u) == 0) red[tid >> 5] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float v = (tid < (tcount >> 5)) ? red[tid] : 0.0f;
        v = simd_max(v);
        if (tid == 0) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float qs = max(red[0] / 127.0f, 1e-12f);
    if (tid == 0) QS[row] = qs;
    const float inv_qs = 1.0f / qs;
    for (int c = int(tid); c < K; c += int(tcount))
        xqr[c] = (char)clamp((int)round(xr[c] * inv_qs), -127, 127);
}

// I4G64S xq8p fused attention projections, M==1 (decode path).
// Same flattened-row-space structure as ink_attnproj_fused_mv1, but the activation
// side is pre-quantized int8: XQ replaces X (same float-unit offsets now in BYTES),
// QS per-row scale. Integer dot per 64-col group, exactly like
// ink_linear_i4g64s_mv1_xq8p: contrib = sc * qs * (float(idot) - zn * float(isum)).
// HOST GUARANTEE: every active projection is I4G64S (is_f32[pi]==3) — the host
// falls back to the fp32 fused kernel otherwise, so this kernel asserts nothing.
kernel void ink_attnproj_fused_mv1_xq8p(
    device const uchar* W   [[buffer(0)]],
    device const char* XQ   [[buffer(1)]],   // dense rows, byte offsets = x_off4 (K units)
    device float* Yq        [[buffer(2)]],
    device float* Yk        [[buffer(3)]],
    device float* Yv        [[buffer(4)]],
    device float* Yr        [[buffer(5)]],
    device float* Ysinks    [[buffer(6)]],
    device float* Ygate     [[buffer(7)]],
    device float* Yksc      [[buffer(8)]],
    device float* Yvsc      [[buffer(9)]],
    constant InkAttnProjFusedParams& P [[buffer(10)]],
    device const float* QS  [[buffer(11)]],  // per-row quant scales, same row index space as XQ
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5, lane = tid & 31;
    const int flat = int(tg) * 32 + int(sg) * 4;
    if (flat >= int(P.total_rows)) return;
    int pi = 0;
    while (pi + 1 < int(P.nproj) && flat >= int(P.rowbase[pi + 1])) ++pi;
    if (P.n_rows[pi] == 0) return;
    const int row0 = flat - int(P.rowbase[pi]);
    const uint Np = P.n_rows[pi];
    if (row0 >= int(Np)) return;
    const bool h1 = (row0 + 1) < int(Np), h2 = (row0 + 2) < int(Np), h3 = (row0 + 3) < int(Np);
    constexpr int K = 2304;
    device const uchar* wbase = W + P.w_off[pi];
    device const char* xq0 = XQ + P.x_off4[pi];   // x_off4 == row index * K for M==1
    const float qs = QS[P.x_off4[pi] / K];        // dense row space: row = off/K exactly

    const int ng = K >> 6;
    const size_t plane_sz = (size_t)Np * ng * 2;
    device const half* scales = (device const half*)wbase;
    device const half* znegs  = (device const half*)(wbase + plane_sz);
    device const uchar* qbase = wbase + plane_sz * 2;
    const int Kp = K >> 1;
    device const uchar* r0p = qbase + (size_t)row0 * Kp;
    device const uchar* r1p = qbase + (size_t)(row0 + (h1 ? 1 : 0)) * Kp;
    device const uchar* r2p = qbase + (size_t)(row0 + (h2 ? 2 : 0)) * Kp;
    device const uchar* r3p = qbase + (size_t)(row0 + (h3 ? 3 : 0)) * Kp;
    float a0i = 0.f, a1i = 0.f, a2i = 0.f, a3i = 0.f;
    for (int g = int(lane); g < ng; g += 32) {
        device const char4* xq4 = (device const char4*)(xq0 + g * 64);
        char xc[64];
        int isum = 0;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            const char4 v = xq4[t];
            xc[t * 4 + 0] = v.x; xc[t * 4 + 1] = v.y; xc[t * 4 + 2] = v.z; xc[t * 4 + 3] = v.w;
            isum += int(v.x) + int(v.y) + int(v.z) + int(v.w);
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const bool hr = (r == 0) || (r == 1 && h1) || (r == 2 && h2) || (r == 3 && h3);
            if (!hr) continue;
            device const uchar* rp = (r == 0) ? r0p : (r == 1) ? r1p : (r == 2) ? r2p : r3p;
            device const uint4* pp = (device const uint4*)(rp + g * 32);
            const uint4 u0 = pp[0], u1 = pp[1];
            const uint us[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
            int idot = 0;
            #pragma unroll
            for (int wi = 0; wi < 8; ++wi) {
                const uint ue = us[wi] & 0x0F0F0F0Fu;
                const uint uo = (us[wi] >> 4) & 0x0F0F0F0Fu;
                const uchar4 qbe = as_type<uchar4>(ue);
                const uchar4 qbo = as_type<uchar4>(uo);
                idot += int(qbe.x) * int(xc[wi * 8 + 0]) + int(qbo.x) * int(xc[wi * 8 + 1])
                      + int(qbe.y) * int(xc[wi * 8 + 2]) + int(qbo.y) * int(xc[wi * 8 + 3])
                      + int(qbe.z) * int(xc[wi * 8 + 4]) + int(qbo.z) * int(xc[wi * 8 + 5])
                      + int(qbe.w) * int(xc[wi * 8 + 6]) + int(qbo.w) * int(xc[wi * 8 + 7]);
            }
            const int row = row0 + r;
            const float sc = float(scales[(size_t)row * ng + g]);
            const float zn = float(znegs[(size_t)row * ng + g]);
            const float contrib = sc * qs * (float(idot) - zn * float(isum));
            if (r == 0) a0i += contrib;
            else if (r == 1) a1i += contrib;
            else if (r == 2) a2i += contrib;
            else a3i += contrib;
        }
    }
    const float v0s = simd_sum(a0i);
    const float v1s = simd_sum(a1i);
    const float v2s = simd_sum(a2i);
    const float v3s = simd_sum(a3i);
    device float* youtq = Yq;
    switch (P.out_idx[pi]) {
        case 0: youtq = Yq; break;
        case 1: youtq = Yk; break;
        case 2: youtq = Yv; break;
        case 3: youtq = Yr; break;
        case 4: youtq = Ysinks; break;
        case 5: youtq = Ygate; break;
        case 6: youtq = Yksc; break;
        default: youtq = Yvsc; break;
    }
    youtq = (device float*)((device uchar*)youtq + P.out_off[pi]);
    if (lane == 0) {
        youtq[row0] = v0s;
        if (h1) youtq[row0 + 1] = v1s;
        if (h2) youtq[row0 + 2] = v2s;
        if (h3) youtq[row0 + 3] = v3s;
    }
}

// I4G64S xq8p fused attention projections, M in [2,16] (verify windows).
// Row-pair structure mirroring ink_attnproj_fused_mv; per-batch-row xq reads use the
// dense-row layout XQ[(rowbase + i) * K] where rowbase = x_off4[pi]/K.
kernel void ink_attnproj_fused_mv_xq8p(
    device const uchar* W   [[buffer(0)]],
    device const char* XQ   [[buffer(1)]],
    device float* Yq        [[buffer(2)]],
    device float* Yk        [[buffer(3)]],
    device float* Yv        [[buffer(4)]],
    device float* Yr        [[buffer(5)]],
    device float* Ysinks    [[buffer(6)]],
    device float* Ygate     [[buffer(7)]],
    device float* Yksc      [[buffer(8)]],
    device float* Yvsc      [[buffer(9)]],
    constant InkAttnProjFusedParams& P [[buffer(10)]],
    device const float* QS  [[buffer(11)]],
    constant int& M         [[buffer(12)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5, lane = tid & 31;
    const int flat = int(tg) * 16 + int(sg) * 2;
    if (flat >= int(P.total_rows)) return;
    int pi = 0;
    while (pi + 1 < int(P.nproj) && flat >= int(P.rowbase[pi + 1])) ++pi;
    if (P.n_rows[pi] == 0) return;
    const int row0 = flat - int(P.rowbase[pi]);
    const uint Np = P.n_rows[pi];
    if (row0 >= int(Np)) return;
    const bool has1 = (row0 + 1) < int(Np);
    constexpr int K = 2304;
    device const uchar* wbase = W + P.w_off[pi];
    device const char* xq0 = XQ + P.x_off4[pi];
    const int qrow0 = int(P.x_off4[pi]) / K;

    device float* yout = Yq;
    switch (P.out_idx[pi]) {
        case 0: yout = Yq; break;
        case 1: yout = Yk; break;
        case 2: yout = Yv; break;
        case 3: yout = Yr; break;
        case 4: yout = Ysinks; break;
        case 5: yout = Ygate; break;
        case 6: yout = Yksc; break;
        default: yout = Yvsc; break;
    }
    yout = (device float*)((device uchar*)yout + P.out_off[pi]);

    const int ng = K >> 6;
    const size_t plane_sz = (size_t)Np * ng * 2;
    device const half* scales = (device const half*)wbase;
    device const half* znegs  = (device const half*)(wbase + plane_sz);
    device const uchar* qbase = wbase + plane_sz * 2;
    const int Kp = K >> 1;
    device const uchar* r0p = qbase + (size_t)row0 * Kp;
    device const uchar* r1p = qbase + (size_t)(row0 + (has1 ? 1 : 0)) * Kp;
    float a0i[16], a1i[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) { a0i[i] = 0.f; a1i[i] = 0.f; }
    for (int g = int(lane); g < ng; g += 32) {
        device const uint4* p0 = (device const uint4*)(r0p + g * 32);
        device const uint4* p1 = (device const uint4*)(r1p + g * 32);
        const uint4 u00 = p0[0], u01 = p0[1];
        const uint4 u10 = p1[0], u11 = p1[1];
        const uint us0[8] = {u00.x, u00.y, u00.z, u00.w, u01.x, u01.y, u01.z, u01.w};
        const uint us1[8] = {u10.x, u10.y, u10.z, u10.w, u11.x, u11.y, u11.z, u11.w};
        // expand weight nibbles once per group; shared across all M rows
        uchar qe0[64], qo0[64], qe1[64], qo1[64];
        #pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            const uint ue0 = us0[wi] & 0x0F0F0F0Fu;
            const uint uo0 = (us0[wi] >> 4) & 0x0F0F0F0Fu;
            const uchar4 be0 = as_type<uchar4>(ue0), bo0 = as_type<uchar4>(uo0);
            qe0[wi * 8 + 0] = (uchar)be0.x; qo0[wi * 8 + 0] = (uchar)bo0.x;
            qe0[wi * 8 + 1] = (uchar)be0.y; qo0[wi * 8 + 1] = (uchar)bo0.y;
            qe0[wi * 8 + 2] = (uchar)be0.z; qo0[wi * 8 + 2] = (uchar)bo0.z;
            qe0[wi * 8 + 3] = (uchar)be0.w; qo0[wi * 8 + 3] = (uchar)bo0.w;
            const uint ue1 = us1[wi] & 0x0F0F0F0Fu;
            const uint uo1 = (us1[wi] >> 4) & 0x0F0F0F0Fu;
            const uchar4 be1 = as_type<uchar4>(ue1), bo1 = as_type<uchar4>(uo1);
            qe1[wi * 8 + 0] = (uchar)be1.x; qo1[wi * 8 + 0] = (uchar)bo1.x;
            qe1[wi * 8 + 1] = (uchar)be1.y; qo1[wi * 8 + 1] = (uchar)bo1.y;
            qe1[wi * 8 + 2] = (uchar)be1.z; qo1[wi * 8 + 2] = (uchar)bo1.z;
            qe1[wi * 8 + 3] = (uchar)be1.w; qo1[wi * 8 + 3] = (uchar)bo1.w;
            // replicate to the full 64 columns: even cols interleave qe, odd qo
        }
        for (int i = 0; i < M; ++i) {
            device const char4* xq4 = (device const char4*)(xq0 + (size_t)i * K + g * 64);
            char xc[64];
            int isum = 0;
            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                const char4 v = xq4[t];
                xc[t * 4 + 0] = v.x; xc[t * 4 + 1] = v.y; xc[t * 4 + 2] = v.z; xc[t * 4 + 3] = v.w;
                isum += int(v.x) + int(v.y) + int(v.z) + int(v.w);
            }
            const float qs_i = QS[qrow0 + i];
            int idot0 = 0, idot1 = 0;
            #pragma unroll
            for (int c = 0; c < 64; ++c) {
                const int tilebase = (c >> 3) * 8;
                const int pos = c & 7;
                const int wq0 = (pos & 1) ? int(qo0[tilebase + (pos >> 1)]) : int(qe0[tilebase + (pos >> 1)]);
                const int wq1 = (pos & 1) ? int(qo1[tilebase + (pos >> 1)]) : int(qe1[tilebase + (pos >> 1)]);
                idot0 += wq0 * int(xc[c]);
                idot1 += wq1 * int(xc[c]);
            }
            const float sc0v = float(scales[(size_t)row0 * ng + g]);
            const float zn0v = float(znegs[(size_t)row0 * ng + g]);
            a0i[i] += sc0v * qs_i * (float(idot0) - zn0v * float(isum));
            if (has1) {
                const float sc1v = float(scales[(size_t)(row0 + 1) * ng + g]);
                const float zn1v = float(znegs[(size_t)(row0 + 1) * ng + g]);
                a1i[i] += sc1v * qs_i * (float(idot1) - zn1v * float(isum));
            }
        }
    }
    for (int i = 0; i < M; ++i) {
        const float v0 = simd_sum(a0i[i]);
        if (lane == 0) yout[(size_t)i * Np + row0] = v0;
        if (has1) {
            const float v1 = simd_sum(a1i[i]);
            if (lane == 0) yout[(size_t)i * Np + row0 + 1] = v1;
        }
    }
}




