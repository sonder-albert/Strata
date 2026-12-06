// ink_metal_ops.metal - Fused 48-Visit Inkling2Loop Metal Shaders
// Implements bit-exact Thinking Machines Inkling-2-Mini ops:
//   - Embedding lookup + embed_norm (bypassing embed_norm for Vision image tokens!)
//   - k1_attn_res_mix: Kimi Attention-Residuals depth mix (S=1..6 states, Q=1/3/4 queries)
//   - k1_loop_ctrl: Rank-64 tanh Gain/Forget loop controller + RMSNorm
//   - k2_sconv4_step: 4-tap causal ShortConv (static + global dynamic taps, 1/sqrt(5) vs 1/3)
//     supporting both sequential chunked prefill AND multi-slot continuous batching (c=1..64)!
//   - k2_qkvr_clip_tau_kv: L2 clip (22.627417 on Q/K, 8.0 on R), parameterless V RMSNorm,
//     global log-pos tau(pos), and KV cache write (SWA-1024 ring or Global linear, FP16 or FP8_E4M3)
//   - k3_relpos_sink_gqa: 24:8 GQA Flash-SWA/Global Attention with learned RelPos bias [16,1025]
//     + per-query attention sinks + fused sigmoid(gate_attn), multi-slot (c=1..64) & prefill!
//   - k4_router_topk8: exact F32 Top-8/128 sigmoid router with bias selection & route_scale=8.0
//   - k5_softcap_argmax: 30.0 * tanh(z / 30.0) + deterministic first-max GPU argmax
// 100% MIT clean-room implementation.
#include <metal_stdlib>
using namespace metal;

#define INK_D 2304
#define INK_NH 24
#define INK_NKV 8
#define INK_HD 128
#define INK_DREL 16
#define INK_RMS_EPS 1e-6f

static inline float ops_bf16_to_f32(ushort b) { return as_type<float>(uint(b) << 16); }

static inline float4 ops_bf16x4_to_f32(ushort4 b) {
    return float4(as_type<float>(uint(b.x) << 16), as_type<float>(uint(b.y) << 16),
                  as_type<float>(uint(b.z) << 16), as_type<float>(uint(b.w) << 16));
}

// ---- FP8 E4M3FN KV-cache codec (per-tensor CONSTANT scales, norm-bound derived) ----
// K is L2-clipped to vector norm <= 22.627416997969522, so |K_i| <= 22.627417 always.
// V is RMSNorm'ed to rms 1 over 128 dims, so |V_i| <= sqrt(128) = 11.313708499.
// Constant per-tensor scales mean ZERO scale storage/bandwidth: FP8 KV is exactly half
// the FP16 footprint. Offline SNR on real KV dumps (/tmp/ink_kv_dump, 2026-11-29):
//   const-bound 31.5 dB both K/V vs per-token-per-head 32.2/33.5 dB -> v1 keeps it simple.
// No saturation in practice: observed max |K| = 21.75 of 22.63 bound, |V| = 11.25 of 11.31.
#define INK_KV_FP8_KSCALE (22.627416997969522f / 448.0f)
#define INK_KV_FP8_VSCALE (11.313708498984761f / 448.0f)

// IEEE FP8 E4M3FN decode (NaN bit pattern decodes to 0, matching the weight-side LUT)
static inline float ops_fp8e4m3_to_f32(uint c) {
    const uint mag = c & 0x7Fu;
    if (mag == 0x7Fu) return 0.0f;
    const uint exp = mag >> 3;
    const uint man = mag & 7u;
    float v = (exp == 0u) ? (float(man) * (1.0f / 512.0f))
                          : as_type<float>(((exp + 120u) << 23) | (man << 20));
    return (c & 0x80u) ? -v : v;
}

static inline float4 ops_fp8x4_to_f32(uchar4 q) {
    return float4(ops_fp8e4m3_to_f32(q.x), ops_fp8e4m3_to_f32(q.y),
                  ops_fp8e4m3_to_f32(q.z), ops_fp8e4m3_to_f32(q.w));
}

// FP32 -> FP8 E4M3FN encode, round-to-nearest-even, saturating to +-448 (zero NaN emission).
// Matches the host reference f32_to_fp8_e4m3() in ink_batch.h except exact ties, which
// round to even here vs half-up there (measure-zero for continuous KV values).
static inline uchar ops_f32_to_fp8e4m3(float x) {
    if (!(x == x)) return uchar(0);
    const uint sign = (x < 0.0f) ? 0x80u : 0x00u;
    const float ax = fabs(x);
    if (ax >= 448.0f) return uchar(sign | 0x7Eu);
    if (ax < (1.0f / 1024.0f)) return uchar(sign);
    const uint u = as_type<uint>(ax);
    const int exp = int((u >> 23) & 0xFFu) - 127;
    if (exp < -6) {
        // subnormal: step 2^-9; round-half-away matches lround(ax*512) for ax >= 2^-10
        const int man = int(floor(ax * 512.0f + 0.5f));
        if (man > 7) return uchar(sign | 0x08u);
        return uchar(sign | uint(man & 7));
    }
    int e4 = exp + 7;
    // round-to-nearest-even on the top 3 mantissa bits
    const uint m = u & 0x7FFFFFu;
    const uint man3 = m >> 20;
    const uint rem = m & 0xFFFFFu;
    uint man = man3;
    if (rem > 0x80000u || (rem == 0x80000u && (man3 & 1u))) ++man;
    if (man >= 8u) { man = 0u; ++e4; }
    if (e4 > 15 || (e4 == 15 && man >= 7u)) return uchar(sign | 0x7Eu);
    return uchar(sign | (uint(e4) << 3) | (man & 7u));
}

static inline float ops_tg_sum(float v, threadgroup float* sh, uint tid, uint nthr) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31u) == 0u) sh[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = 0.0f;
    const uint nw = (nthr + 31u) >> 5;
    for (uint i = 0; i < nw; ++i) r += sh[i];
    return r;
}

// ============================================================================
// 1. Embedding Lookup + RMSNorm (BF16 or Q8_ROW) + Vision Bypass
//    is_img[m] == 1 -> copy img_embeds[m, :] directly WITHOUT embed_norm!
//    grid (M, 1, 1), 256 threads
// ============================================================================
kernel void ink_embed_bf16(
    device const ushort* embed_w  [[buffer(0)]],
    device const float* norm_w    [[buffer(1)]],
    device const int* tok_ids     [[buffer(2)]],
    device const uchar* is_img    [[buffer(3)]],
    device const float* img_emb   [[buffer(4)]],
    device float* cur_out         [[buffer(5)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[8];
    if (is_img && is_img[m] != 0) {
        for (uint d = tid; d < INK_D; d += 256)
            cur_out[(size_t)m * INK_D + d] = img_emb[(size_t)m * INK_D + d];
        return;
    }
    const int id = tok_ids[m];
    device const ushort* row = embed_w + (size_t)id * INK_D;
    float ss = 0.0f;
    for (uint d = tid; d < INK_D; d += 256) {
        const float v = ops_bf16_to_f32(row[d]);
        ss += v * v;
    }
    const float inv = rsqrt(ops_tg_sum(ss, sh, tid, 256) / float(INK_D) + INK_RMS_EPS);
    for (uint d = tid; d < INK_D; d += 256) {
        cur_out[(size_t)m * INK_D + d] = ops_bf16_to_f32(row[d]) * inv * norm_w[d];
    }
}

kernel void ink_embed_q8row(
    device const uchar* embed_w   [[buffer(0)]],
    device const float* norm_w    [[buffer(1)]],
    device const int* tok_ids     [[buffer(2)]],
    device const uchar* is_img    [[buffer(3)]],
    device const float* img_emb   [[buffer(4)]],
    device float* cur_out         [[buffer(5)]],
    constant int& V_padded        [[buffer(6)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[8];
    if (is_img && is_img[m] != 0) {
        for (uint d = tid; d < INK_D; d += 256)
            cur_out[(size_t)m * INK_D + d] = img_emb[(size_t)m * INK_D + d];
        return;
    }
    const int id = tok_ids[m];
    const float sc = ((device const float*)embed_w)[id];
    device const char* row = (device const char*)(embed_w + (size_t)V_padded * 4) + (size_t)id * INK_D;
    float ss = 0.0f;
    for (uint d = tid; d < INK_D; d += 256) {
        const float v = float(row[d]) * sc;
        ss += v * v;
    }
    const float inv = rsqrt(ops_tg_sum(ss, sh, tid, 256) / float(INK_D) + INK_RMS_EPS);
    for (uint d = tid; d < INK_D; d += 256) {
        cur_out[(size_t)m * INK_D + d] = float(row[d]) * sc * inv * norm_w[d];
    }
}

// ============================================================================
// 2. Kimi Attention-Residuals Depth Mix (Fused RMSNorm + Dot + Softmax + Weighted Sum)
//    states_buf: contiguous [n_blocks_max, M_stride, INK_D] where slots 0..n_blocks-1 hold blocks
//    cur: [M, INK_D] (appended as state index n_blocks -> total S = n_blocks + 1 <= 8)
//    queries: [n_queries, INK_D] F32 (n_queries in {1, 3, 4})
//    out: [n_queries, M, INK_D] F32 (or [M, INK_D] when n_queries==1)
//    grid (M, 1, 1), 256 threads
// ============================================================================
kernel void ink_attn_res_mix(
    device const float* blocks_buf [[buffer(0)]],
    device const float* cur_buf    [[buffer(1)]],
    device const float* queries    [[buffer(2)]],
    device float* out_buf          [[buffer(3)]],
    constant int& n_blocks         [[buffer(4)]],
    constant int& block_stride     [[buffer(5)]],  // floats between consecutive block slots (= M_max * 2304)
    constant int& M_stride         [[buffer(6)]],  // floats between consecutive query outputs (= M * 2304)
    constant int& n_queries        [[buffer(7)]],
    constant int& block_offset     [[buffer(8)]],  // starting block slot index (0 normally, len(prelude)+1 for core bank)
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[8];
    threadgroup float inv_s[8];
    threadgroup float probs[4][8];

    const int S = n_blocks + 1;  // <= 8
    // 1. Compute RMS inv for each state s in 0..S-1
    for (int s = 0; s < S; ++s) {
        device const float* sp = (s < n_blocks)
            ? (blocks_buf + (size_t)(block_offset + s) * block_stride + (size_t)m * INK_D)
            : (cur_buf + (size_t)m * INK_D);
        float ss = 0.0f;
        for (uint d = tid; d < INK_D; d += 256) {
            const float v = sp[d];
            ss += v * v;
        }
        const float tot = ops_tg_sum(ss, sh, tid, 256);
        if (tid == 0) inv_s[s] = rsqrt(tot / float(INK_D) + INK_RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. For each query q in 0..n_queries-1, compute scores[s] = dot(normed_s, q) / sqrt(2304) and softmax
    const float inv_sqrt_d = 1.0f / 48.0f;  // sqrt(2304) == 48.0 exact!
    for (int q = 0; q < n_queries; ++q) {
        device const float* qv = queries + (size_t)q * INK_D;
        for (int s = 0; s < S; ++s) {
            device const float* sp = (s < n_blocks)
                ? (blocks_buf + (size_t)(block_offset + s) * block_stride + (size_t)m * INK_D)
                : (cur_buf + (size_t)m * INK_D);
            const float inv = inv_s[s];
            float dt = 0.0f;
            for (uint d = tid; d < INK_D; d += 256) dt += sp[d] * qv[d];
            const float score = ops_tg_sum(dt, sh, tid, 256) * inv * inv_sqrt_d;
            if (tid == 0) probs[q][s] = score;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float mx = -1e30f;
            for (int s = 0; s < S; ++s) mx = max(mx, probs[q][s]);
            float sum = 0.0f;
            for (int s = 0; s < S; ++s) {
                probs[q][s] = exp(probs[q][s] - mx);
                sum += probs[q][s];
            }
            const float isum = 1.0f / sum;
            for (int s = 0; s < S; ++s) probs[q][s] *= isum * inv_s[s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Weighted sum of normed states -> out[q, m, :]
        device float* dst = out_buf + (size_t)q * M_stride + (size_t)m * INK_D;
        for (uint d = tid; d < INK_D; d += 256) {
            float acc = 0.0f;
            for (int s = 0; s < S; ++s) {
                device const float* sp = (s < n_blocks)
                    ? (blocks_buf + (size_t)(block_offset + s) * block_stride + (size_t)m * INK_D)
                    : (cur_buf + (size_t)m * INK_D);
                acc = fma(probs[q][s], sp[d], acc);
            }
            dst[d] = acc;
        }
    }
}

// Fused Attention-Residual Depth Mix + RMSNorm (kills 90+ GPU barriers/token when !has_msgs!)
// norm_w_all: [n_queries, INK_D] OR single [INK_D] when n_queries == 1; norm_stride = 0 for shared or INK_D for per-query
kernel void ink_attn_res_mix_norm(
    device const float* blocks_buf [[buffer(0)]],
    device const float* cur_buf    [[buffer(1)]],
    device const float* queries    [[buffer(2)]],
    device const float* norm_w0    [[buffer(3)]],
    device const float* norm_w1    [[buffer(4)]],
    device const float* norm_w2    [[buffer(5)]],
    device float* out_buf          [[buffer(6)]],
    constant int& n_blocks         [[buffer(7)]],
    constant int& block_stride     [[buffer(8)]],
    constant int& M_stride         [[buffer(9)]],
    constant int& n_queries        [[buffer(10)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[8];
    threadgroup float inv_s[8];
    threadgroup float probs[4][8];
    const int S = n_blocks + 1;
    for (int s = 0; s < S; ++s) {
        device const float* sp = (s < n_blocks)
            ? (blocks_buf + (size_t)s * block_stride + (size_t)m * INK_D)
            : (cur_buf + (size_t)m * INK_D);
        float ss = 0.0f;
        for (uint d = tid; d < INK_D; d += 256) { const float v = sp[d]; ss += v * v; }
        const float tot = ops_tg_sum(ss, sh, tid, 256);
        if (tid == 0) inv_s[s] = rsqrt(tot / float(INK_D) + INK_RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sqrt_d = 1.0f / 48.0f;
    for (int q = 0; q < n_queries; ++q) {
        device const float* qv = queries + (size_t)q * INK_D;
        for (int s = 0; s < S; ++s) {
            device const float* sp = (s < n_blocks)
                ? (blocks_buf + (size_t)s * block_stride + (size_t)m * INK_D)
                : (cur_buf + (size_t)m * INK_D);
            float dt = 0.0f;
            for (uint d = tid; d < INK_D; d += 256) dt += sp[d] * qv[d];
            const float score = ops_tg_sum(dt, sh, tid, 256) * inv_s[s] * inv_sqrt_d;
            if (tid == 0) probs[q][s] = score;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float mx = -1e30f;
            for (int s = 0; s < S; ++s) mx = max(mx, probs[q][s]);
            float sum = 0.0f;
            for (int s = 0; s < S; ++s) { probs[q][s] = exp(probs[q][s] - mx); sum += probs[q][s]; }
            const float isum = 1.0f / sum;
            for (int s = 0; s < S; ++s) probs[q][s] *= isum * inv_s[s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device float* dst = out_buf + (size_t)q * M_stride + (size_t)m * INK_D;
        device const float* nw = (q == 0) ? norm_w0 : ((q == 1) ? norm_w1 : norm_w2);
        float ss = 0.0f;
        for (uint d = tid; d < INK_D; d += 256) {
            float acc = 0.0f;
            for (int s = 0; s < S; ++s) {
                device const float* sp = (s < n_blocks)
                    ? (blocks_buf + (size_t)s * block_stride + (size_t)m * INK_D)
                    : (cur_buf + (size_t)m * INK_D);
                acc = fma(probs[q][s], sp[d], acc);
            }
            dst[d] = acc;
            ss += acc * acc;
        }
        const float invn = rsqrt(ops_tg_sum(ss, sh, tid, 256) / float(INK_D) + INK_RMS_EPS);
        for (uint d = tid; d < INK_D; d += 256) dst[d] = dst[d] * invn * nw[d];
    }
}

// ============================================================================
// 3. Fused Rank-64 tanh Loop Controller + Optional RMSNorm
//    Step A (ink_ctrl_cat_rms): build cat [M, 4608] = [rms(cur); rms(msg)]
//    (then ink_linear_f32 computes gate [M, 64] = W_down @ cat)
//    Step B (ink_ctrl_apply_norm): out[m, d] = ((1 - tanh(W_forget @ gate)) * cur + tanh(W_gain @ gate) * msg)
//                                  followed optionally by RMSNorm(norm_w)!
// ============================================================================
kernel void ink_ctrl_cat_rms(
    device const float* cur_buf [[buffer(0)]],
    device const float* msg_buf [[buffer(1)]],
    device float* cat_out       [[buffer(2)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[8];
    device const float* cp = cur_buf + (size_t)m * INK_D;
    device const float* mp = msg_buf + (size_t)m * INK_D;
    float ssc = 0.0f, ssm = 0.0f;
    for (uint d = tid; d < INK_D; d += 256) {
        const float cv = cp[d], mv = mp[d];
        ssc += cv * cv;
        ssm += mv * mv;
    }
    const float invc = rsqrt(ops_tg_sum(ssc, sh, tid, 256) / float(INK_D) + INK_RMS_EPS);
    const float invm = rsqrt(ops_tg_sum(ssm, sh, tid, 256) / float(INK_D) + INK_RMS_EPS);
    device float* dst = cat_out + (size_t)m * (2 * INK_D);
    for (uint d = tid; d < INK_D; d += 256) {
        dst[d] = cp[d] * invc;
        dst[INK_D + d] = mp[d] * invm;
    }
}

// grid (M, 1, 1), 256 threads
kernel void ink_ctrl_apply_norm(
    device const float* cur_buf  [[buffer(0)]],
    device const float* msg_buf  [[buffer(1)]],
    device const float* gate_buf [[buffer(2)]],  // [M, 64]
    device const float* w_gain   [[buffer(3)]],  // [2304, 64]
    device const float* w_forget [[buffer(4)]],  // [2304, 64]
    device const float* norm_w   [[buffer(5)]],  // [2304] (applied if do_norm != 0)
    device float* out_buf        [[buffer(6)]],  // [M, 2304]
    constant int& do_norm        [[buffer(7)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[8];
    threadgroup float g_sh[64];
    if (tid < 64) g_sh[tid] = gate_buf[(size_t)m * 64 + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* cp = cur_buf + (size_t)m * INK_D;
    device const float* mp = msg_buf + (size_t)m * INK_D;
    device float* dst = out_buf + (size_t)m * INK_D;

    float ss = 0.0f;
    for (uint d = tid; d < INK_D; d += 256) {
        device const float4* wg = (device const float4*)(w_gain + (size_t)d * 64);
        device const float4* wf = (device const float4*)(w_forget + (size_t)d * 64);
        float sg = 0.0f, sf = 0.0f;
        for (int r = 0; r < 16; ++r) {
            const float4 gv = float4(g_sh[4*r], g_sh[4*r+1], g_sh[4*r+2], g_sh[4*r+3]);
            sg += dot(wg[r], gv);
            sf += dot(wf[r], gv);
        }
        const float g_act = tanh(clamp(sg, -15.0f, 15.0f));
        const float f_act = tanh(clamp(sf, -15.0f, 15.0f));
        const float v = (1.0f - f_act) * cp[d] + g_act * mp[d];
        dst[d] = v;
        ss += v * v;
    }
    if (do_norm) {
        const float inv = rsqrt(ops_tg_sum(ss, sh, tid, 256) / float(INK_D) + INK_RMS_EPS);
        for (uint d = tid; d < INK_D; d += 256) dst[d] = dst[d] * inv * norm_w[d];
    }
}

// Fast batched controller fuse + RMSNorm for M > 8 (sg_buf = W_gain @ gate, sf_buf = W_forget @ gate via simdgroup_matrix!)
// ctrlgate pass-bias (opt-in): bias_pair points at the firing's [forget(2304), message(2304)]
// bias pair; has_bias != 0 adds it to the pre-tanh logits. Default path (has_bias == 0)
// keeps the original instruction order and is bit-identical.
kernel void ink_ctrl_fuse_norm(
    device const float* cur_buf [[buffer(0)]],
    device const float* msg_buf [[buffer(1)]],
    device const float* sg_buf  [[buffer(2)]],
    device const float* sf_buf  [[buffer(3)]],
    device const float* norm_w  [[buffer(4)]],
    device float* out_buf       [[buffer(5)]],
    device const float* bias_pair [[buffer(6)]],  // ctrlgate: [forget 2304][message 2304] fp32
    constant int& has_bias      [[buffer(7)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[8];
    const size_t off = (size_t)m * INK_D;
    device const float* cp = cur_buf + off;
    device const float* mp = msg_buf + off;
    device const float* sgp = sg_buf + off;
    device const float* sfp = sf_buf + off;
    device float* dst = out_buf + off;
    float ss = 0.0f;
    for (uint d = tid; d < INK_D; d += 256) {
        float fl = sfp[d], gl = sgp[d];
        if (has_bias) { fl += bias_pair[d]; gl += bias_pair[INK_D + d]; }
        const float v = (1.0f - tanh(clamp(fl, -15.0f, 15.0f))) * cp[d]
                      + tanh(clamp(gl, -15.0f, 15.0f)) * mp[d];
        dst[d] = v;
        ss += v * v;
    }
    const float inv = rsqrt(ops_tg_sum(ss, sh, tid, 256) / float(INK_D) + INK_RMS_EPS);
    for (uint d = tid; d < INK_D; d += 256) dst[d] = dst[d] * inv * norm_w[d];
}

// Ultra-fast 40-core parallel Rank-64 controller Gain/Forget apply for M <= 8!
// grid (144, M, 1), 256 threads = 16 rows/TG x 16 lanes/row (100% coalesced 256-byte reads, 40x faster than 1-TG!)
// ctrlgate pass-bias (opt-in): bias_pair = the firing's [forget 2304][message 2304] pair;
// has_bias == 0 keeps the original numerics bit-identical.
kernel void ink_ctrl_gf_64(
    device const float* cur_buf  [[buffer(0)]],
    device const float* msg_buf  [[buffer(1)]],
    device const float* gate_buf [[buffer(2)]],  // [M, 64]
    device const float* w_gain   [[buffer(3)]],  // [2304, 64]
    device const float* w_forget [[buffer(4)]],  // [2304, 64]
    device float* out_buf        [[buffer(5)]],  // [M, 2304]
    device const float* bias_pair [[buffer(6)]],
    constant int& has_bias       [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    threadgroup float g_sh[64];
    const int m = int(tgp.y);
    if (tid < 64) g_sh[tid] = gate_buf[(size_t)m * 64 + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int local_row = int(tid >> 4);   // 0..15
    const int k4 = int(tid & 15u);         // 0..15 -> 4 floats each = 64 floats total!
    const int d = int(tgp.x) * 16 + local_row;
    if (d >= INK_D) return;
    const float4 gv = float4(g_sh[4 * k4], g_sh[4 * k4 + 1], g_sh[4 * k4 + 2], g_sh[4 * k4 + 3]);
    float sg = dot(((device const float4*)(w_gain + (size_t)d * 64))[k4], gv);
    float sf = dot(((device const float4*)(w_forget + (size_t)d * 64))[k4], gv);
    // 16-lane butterfly reduction within half-simdgroup (zero barriers!)
    sg += simd_shuffle_xor(sg, ushort(1)); sf += simd_shuffle_xor(sf, ushort(1));
    sg += simd_shuffle_xor(sg, ushort(2)); sf += simd_shuffle_xor(sf, ushort(2));
    sg += simd_shuffle_xor(sg, ushort(4)); sf += simd_shuffle_xor(sf, ushort(4));
    sg += simd_shuffle_xor(sg, ushort(8)); sf += simd_shuffle_xor(sf, ushort(8));
    if (k4 == 0) {
        const size_t idx = (size_t)m * INK_D + d;
        if (has_bias) { sf += bias_pair[d]; sg += bias_pair[INK_D + d]; }
        out_buf[idx] = (1.0f - tanh(clamp(sf, -15.0f, 15.0f))) * cur_buf[idx]
                     + tanh(clamp(sg, -15.0f, 15.0f)) * msg_buf[idx];
    }
}

// BF16W clone of ink_ctrl_gf_64 for FMT_BF16X gain/forget weights.
// bf16 -> f32 widening is exact, so the dot()/shuffle-xor reduction chain sees the
// identical f32 inputs in the identical order as ink_ctrl_gf_64 on the widened-f32
// originals -> output is bit-identical to the F32 kernel by construction.
kernel void ink_ctrl_gf_64_bf16(
    device const float*  cur_buf  [[buffer(0)]],
    device const float*  msg_buf  [[buffer(1)]],
    device const float*  gate_buf [[buffer(2)]],  // [M, 64]
    device const ushort* w_gain   [[buffer(3)]],  // [2304, 64] bf16
    device const ushort* w_forget [[buffer(4)]],  // [2304, 64] bf16
    device float* out_buf        [[buffer(5)]],  // [M, 2304]
    device const float* bias_pair [[buffer(6)]],
    constant int& has_bias       [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    threadgroup float g_sh[64];
    const int m = int(tgp.y);
    if (tid < 64) g_sh[tid] = gate_buf[(size_t)m * 64 + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int local_row = int(tid >> 4);   // 0..15
    const int k4 = int(tid & 15u);         // 0..15 -> 4 floats each = 64 floats total!
    const int d = int(tgp.x) * 16 + local_row;
    if (d >= INK_D) return;
    const float4 gv = float4(g_sh[4 * k4], g_sh[4 * k4 + 1], g_sh[4 * k4 + 2], g_sh[4 * k4 + 3]);
    float sg = dot(ops_bf16x4_to_f32(((device const ushort4*)(w_gain + (size_t)d * 64))[k4]), gv);
    float sf = dot(ops_bf16x4_to_f32(((device const ushort4*)(w_forget + (size_t)d * 64))[k4]), gv);
    // 16-lane butterfly reduction within half-simdgroup (zero barriers!)
    sg += simd_shuffle_xor(sg, ushort(1)); sf += simd_shuffle_xor(sf, ushort(1));
    sg += simd_shuffle_xor(sg, ushort(2)); sf += simd_shuffle_xor(sf, ushort(2));
    sg += simd_shuffle_xor(sg, ushort(4)); sf += simd_shuffle_xor(sf, ushort(4));
    sg += simd_shuffle_xor(sg, ushort(8)); sf += simd_shuffle_xor(sf, ushort(8));
    if (k4 == 0) {
        const size_t idx = (size_t)m * INK_D + d;
        if (has_bias) { sf += bias_pair[d]; sg += bias_pair[INK_D + d]; }
        out_buf[idx] = (1.0f - tanh(clamp(sf, -15.0f, 15.0f))) * cur_buf[idx]
                     + tanh(clamp(sg, -15.0f, 15.0f)) * msg_buf[idx];
    }
}

// Simple RMSNorm: out[m, d] = x[m, d] * rsqrt(mean(x^2) + eps) * w[d]
kernel void ink_rms_norm(
    device const float* x_in  [[buffer(0)]],
    device const float* w     [[buffer(1)]],
    device float* y_out       [[buffer(2)]],
    constant int& D           [[buffer(3)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[8];
    device const float* xp = x_in + (size_t)m * D;
    float ss = 0.0f;
    for (uint d = tid; d < uint(D); d += 256) {
        const float v = xp[d];
        ss += v * v;
    }
    const float inv = rsqrt(ops_tg_sum(ss, sh, tid, 256) / float(D) + INK_RMS_EPS);
    device float* yp = y_out + (size_t)m * D;
    for (uint d = tid; d < uint(D); d += 256) yp[d] = xp[d] * inv * w[d];
}

// Residual add: out[i] = a[i] + b[i]
kernel void ink_add(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out     [[buffer(2)]],
    constant int& N       [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (int(gid) < N) out[gid] = a[gid] + b[gid];
}


// LoopCD-Hidden linear combination: out[i] = a[i] + w * (a[i] - b[i])
// a = final-pass hidden (h_R in b_cur), b = first-pass hidden (h_1 in b_bank_out)
kernel void ink_axpby_lcd(
    device float* out      [[buffer(0)]],
    device const float* a  [[buffer(1)]],
    device const float* b  [[buffer(2)]],
    constant float& w      [[buffer(3)]],
    constant int& N        [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    if (int(gid) < N) {
        float av = a[gid];
        out[gid] = av + w * (av - b[gid]);
    }
}

// Fast F32 copy: dst[i] = src[i]
kernel void ink_copy_f32(
    device const float* src [[buffer(0)]],
    device float* dst       [[buffer(1)]],
    constant int& N         [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (int(gid) < N) dst[gid] = src[gid];
}

// ============================================================================
// 4. 4-Tap Causal ShortConv (Static + Global Dynamic Taps)
//    Handles BOTH sequential multi-token chunks within a slot AND multi-slot batching (c=1..64)!
//    slot_ids[m]: which request slot (0..63) token m belongs to.
//    Sequential tokens of the SAME slot appear in ascending pos order within the batch, so each
//    slot is processed sequentially along its tokens in the batch (1 threadgroup per active channel block).
//    Wait: even cleaner & 100% race-free for ANY batch composition:
//    Each thread owns channel `c` (grid ceil(C/256), 256 threads) and loops over m = 0..M-1:
//    Because M <= 64 for decode/batching (or chunk <= 512 for prefill) and C = 1024..2304 (4..9 TGs),
//    wait: for prefill M=512, looping 1 thread over 512 tokens would be serial along M.
//    Instead, split into two ultra-fast cases:
//      - ink_sconv4_batched (for decode/verify/batching where each slot has <= 16 tokens in the batch,
//        grid = (n_active_slots, ceil(C/256), 1), 256 threads; per-slot token index list slot_toks!):
//        zero race, full parallelism across slots AND channels!
//      - ink_sconv4_prefill_single_slot (when batch is 1 slot with M tokens):
//        grid = (ceil(M/64), ceil(C/256), 1) reads history for t < 3 and x_in[t-3..t] directly in parallel,
//        then updates history with the last 3 tokens! 100% parallel across M AND C!
// ============================================================================

// Fast general multi-slot ShortConv:
// hist: [max_slots, 3, C] float (for this visit & stream: k/v/attn/mlp)
// slot_tok_off[s], slot_tok_cnt[s], slot_tok_idx[]: tokens belonging to slot s in ascending time order
// static_w: [C, 4] (lag3, lag2, lag1, lag0)
// dyn_taps: optional [M, 8, 4] (lag0, lag1, lag2, lag3) when has_dyn != 0
// grid (n_active_slots, ceil(C/256), 1), 256 threads
kernel void ink_sconv4_multi(
    device const float* x_in        [[buffer(0)]],
    device const float* static_w    [[buffer(1)]],
    device const float* dyn_taps    [[buffer(2)]],
    device float* hist_pool         [[buffer(3)]],
    device const int* active_slots  [[buffer(4)]],
    device const int* slot_tok_off  [[buffer(5)]],
    device const int* slot_tok_cnt  [[buffer(6)]],
    device const int* slot_tok_idx  [[buffer(7)]],
    device float* y_out             [[buffer(8)]],
    constant int& C                 [[buffer(9)]],
    constant int& has_dyn           [[buffer(10)]],
    device float* ring_out          [[buffer(11)]],
    constant int& save_ring         [[buffer(12)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int c = int(tgp.y) * 256 + int(tid);
    if (c >= C) return;
    const int si = int(tgp.x);
    const int slot = active_slots[si];
    const int off = slot_tok_off[si];
    const int cnt = slot_tok_cnt[si];

    device float* h = hist_pool + (size_t)slot * 3 * C;
    float h0 = h[0 * C + c];  // t-3
    float h1 = h[1 * C + c];  // t-2
    float h2 = h[2 * C + c];  // t-1

    const float4 sw = *((device const float4*)(static_w + (size_t)c * 4));
    const float scale = has_dyn ? (1.0f / 3.0f) : 0.4472135954999579f;  // 1/sqrt(5)
    const int hd_idx = c >> 7;  // C=1024, 8 heads x 128

    for (int k = 0; k < cnt; ++k) {
        const int m = slot_tok_idx[off + k];
        const float cur = x_in[(size_t)m * C + c];
        float acc = h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w;
        if (has_dyn) {
            // dyn_taps[m, hd_idx, 0..3]: lag 0=cur, 1=h2, 2=h1, 3=h0
            const float4 dt = *((device const float4*)(dyn_taps + ((size_t)m * 8 + hd_idx) * 4));
            acc += cur * dt.x + h2 * dt.y + h1 * dt.z + h0 * dt.w;
        }
        y_out[(size_t)m * C + c] = (cur + acc) * scale;
        h0 = h1;
        h1 = h2;
        h2 = cur;
        if (save_ring && m < 32) {
            device float* rdst = ring_out + (size_t)m * 3 * C;
            rdst[0 * C + c] = h0;
            rdst[1 * C + c] = h1;
            rdst[2 * C + c] = h2;
        }
    }
    h[0 * C + c] = h0;
    h[1 * C + c] = h1;
    h[2 * C + c] = h2;
}

// Fused attn_sconv + residual update (or block boundary save) — kills 48+ barriers/token!
kernel void ink_sconv4_attn_res(
    device const float* x_in        [[buffer(0)]],
    device const float* static_w    [[buffer(1)]],
    device float* hist_pool         [[buffer(2)]],
    device const int* active_slots  [[buffer(3)]],
    device const int* slot_tok_off  [[buffer(4)]],
    device const int* slot_tok_cnt  [[buffer(5)]],
    device const int* slot_tok_idx  [[buffer(6)]],
    device float* cur_buf           [[buffer(7)]],
    device float* block_dst         [[buffer(8)]],
    device float* ring_out          [[buffer(9)]],
    constant int& save_block        [[buffer(10)]],
    constant int& save_ring         [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int c = int(tgp.y) * 256 + int(tid);
    if (c >= INK_D) return;
    const int si = int(tgp.x);
    const int slot = active_slots[si], off = slot_tok_off[si], cnt = slot_tok_cnt[si];
    device float* h = hist_pool + (size_t)slot * 3 * INK_D;
    float h0 = h[0 * INK_D + c], h1 = h[1 * INK_D + c], h2 = h[2 * INK_D + c];
    const float4 sw = *((device const float4*)(static_w + (size_t)c * 4));
    const float scale = 0.4472135954999579f;
    for (int k = 0; k < cnt; ++k) {
        const int m = slot_tok_idx[off + k];
        const size_t idx = (size_t)m * INK_D + c;
        const float cur = x_in[idx];
        const float y = (cur + h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w) * scale;
        if (save_block) {
            block_dst[idx] = cur_buf[idx];
            cur_buf[idx] = y;
        } else {
            cur_buf[idx] += y;
        }
        h0 = h1; h1 = h2; h2 = cur;
        if (save_ring && m < 32) {
            device float* rdst = ring_out + (size_t)m * 3 * INK_D;
            rdst[0 * INK_D + c] = h0; rdst[1 * INK_D + c] = h1; rdst[2 * INK_D + c] = h2;
        }
    }
    h[0 * INK_D + c] = h0; h[1 * INK_D + c] = h1; h[2 * INK_D + c] = h2;
}

// Fused MoE reduce8 + mlp_sconv + residual add — kills 96 dispatches & 96 barriers/token!
kernel void ink_moe_red8_sconv_add(
    device const float* y_pairs     [[buffer(0)]],
    device const float* static_w    [[buffer(1)]],
    device float* hist_pool         [[buffer(2)]],
    device const int* active_slots  [[buffer(3)]],
    device const int* slot_tok_off  [[buffer(4)]],
    device const int* slot_tok_cnt  [[buffer(5)]],
    device const int* slot_tok_idx  [[buffer(6)]],
    device float* cur_buf           [[buffer(7)]],
    device float* ring_out          [[buffer(8)]],
    constant int& save_ring         [[buffer(9)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int c = int(tgp.y) * 256 + int(tid);
    if (c >= INK_D) return;
    const int si = int(tgp.x);
    const int slot = active_slots[si], off = slot_tok_off[si], cnt = slot_tok_cnt[si];
    device float* h = hist_pool + (size_t)slot * 3 * INK_D;
    float h0 = h[0 * INK_D + c], h1 = h[1 * INK_D + c], h2 = h[2 * INK_D + c];
    const float4 sw = *((device const float4*)(static_w + (size_t)c * 4));
    const float scale = 0.4472135954999579f;
    for (int k = 0; k < cnt; ++k) {
        const int m = slot_tok_idx[off + k];
        float cur = 0.0f;
        for (int e = 0; e < 8; ++e) cur += y_pairs[((size_t)m * 8 + e) * INK_D + c];
        const float y = (cur + h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w) * scale;
        cur_buf[(size_t)m * INK_D + c] += y;
        h0 = h1; h1 = h2; h2 = cur;
        if (save_ring && m < 32) {
            device float* rdst = ring_out + (size_t)m * 3 * INK_D;
            rdst[0 * INK_D + c] = h0; rdst[1 * INK_D + c] = h1; rdst[2 * INK_D + c] = h2;
        }
    }
    h[0 * INK_D + c] = h0; h[1 * INK_D + c] = h1; h[2 * INK_D + c] = h2;
}

// Ultra-fast parallel single-slot prefill ShortConv (100% parallel over M AND C!)
// grid (M, ceil(C/256), 1), 256 threads -> computes y_out[0..M-1] from hist_pool[slot] + x_in[0..M-1]
kernel void ink_sconv4_prefill_single(
    device const float* x_in        [[buffer(0)]],
    device const float* static_w    [[buffer(1)]],
    device const float* dyn_taps    [[buffer(2)]],
    device const float* hist_pool   [[buffer(3)]],
    device float* y_out             [[buffer(4)]],
    constant int& slot              [[buffer(5)]],
    constant int& M                 [[buffer(6)]],
    constant int& C                 [[buffer(7)]],
    constant int& has_dyn           [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int m = int(tgp.x);
    const int c = int(tgp.y) * 256 + int(tid);
    if (m >= M || c >= C) return;
    device const float* h = hist_pool + (size_t)slot * 3 * C;
    const float cur = x_in[(size_t)m * C + c];
    const float h2 = (m >= 1) ? x_in[(size_t)(m - 1) * C + c] : h[2 * C + c];
    const float h1 = (m >= 2) ? x_in[(size_t)(m - 2) * C + c] : h[(1 + m) * C + c];
    const float h0 = (m >= 3) ? x_in[(size_t)(m - 3) * C + c] : h[m * C + c];
    const float4 sw = *((device const float4*)(static_w + (size_t)c * 4));
    const float scale = has_dyn ? (1.0f / 3.0f) : 0.4472135954999579f;
    float acc = h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w;
    if (has_dyn) {
        const float4 dt = *((device const float4*)(dyn_taps + ((size_t)m * 8 + (c >> 7)) * 4));
        acc += cur * dt.x + h2 * dt.y + h1 * dt.z + h0 * dt.w;
    }
    y_out[(size_t)m * C + c] = (cur + acc) * scale;
}

// Update hist_pool[slot] after ink_sconv4_prefill_single (grid ceil(C/256), 256 threads)
kernel void ink_sconv4_prefill_commit(
    device const float* x_in        [[buffer(0)]],
    device float* hist_pool         [[buffer(1)]],
    constant int& slot              [[buffer(2)]],
    constant int& M                 [[buffer(3)]],
    constant int& C                 [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    const int c = int(gid);
    if (c >= C) return;
    device float* h = hist_pool + (size_t)slot * 3 * C;
    const float o0 = h[0 * C + c], o1 = h[1 * C + c], o2 = h[2 * C + c];
    h[0 * C + c] = (M >= 3) ? x_in[(size_t)(M - 3) * C + c] : (M == 2 ? o2 : o1);
    h[1 * C + c] = (M >= 2) ? x_in[(size_t)(M - 2) * C + c] : o2;
    h[2 * C + c] = x_in[(size_t)(M - 1) * C + c];
}

// ============================================================================
// 5. Fused Q/K/V/R Post-Processing + Log-Pos Tau + KV Cache Write
//    - Q [M, 24, 128]: L2 clip (scale q_l2_clip, thr=22.627417), * tau(pos) if global
//    - R [M, 24, 16]:  L2 clip (scale rel_l2_clip, thr=8.0), * tau(pos) if global
//    - K [M, 8, 128]:  L2 clip (no scale, thr=22.627417) -> write to KV cache (FP16 or FP8_E4M3)
//    - V [M, 8, 128]:  parameterless RMSNorm(eps=1e-6) -> write to KV cache (FP16 or FP8_E4M3)
//    grid (M, 24, 1), 128 threads (for Q & R); grid (M, 8, 1), 128 threads (for K & V)
// ============================================================================
static inline float log_pos_tau(int pos) {
    const float r = float(pos + 1) * (1.0f / 8192.0f);
    return 1.0f + 0.1f * log(max(1.0f, r));
}

kernel void ink_qr_clip_tau(
    device float* q_buf           [[buffer(0)]],  // [M, 24, 128] in-place
    device const float* q_scale   [[buffer(1)]],  // [24, 128]
    device float* r_buf           [[buffer(2)]],  // [M, 24, 16] in-place
    device const float* r_scale   [[buffer(3)]],  // [24, 16]
    device const int* pos_buf     [[buffer(4)]],  // [M]
    constant int& is_swa          [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    threadgroup float sh[4];
    const int m = int(tgp.x), h = int(tgp.y);
    const float tau = is_swa ? 1.0f : log_pos_tau(pos_buf[m]);

    // Q head [128]
    device float* qp = q_buf + ((size_t)m * INK_NH + h) * INK_HD;
    const float qv = qp[tid] * q_scale[h * INK_HD + tid];
    const float qss = ops_tg_sum(qv * qv, sh, tid, 128);
    const float qfac = min(1.0f, 22.627416997969522f / (sqrt(qss) + 1e-6f)) * tau;
    qp[tid] = qv * qfac;

    // R head [16] handled by lanes 0..15
    if (tid < 16) {
        device float* rp = r_buf + ((size_t)m * INK_NH + h) * INK_DREL;
        const float rv = rp[tid] * r_scale[h * INK_DREL + tid];
        float rss = rv * rv;
        rss += simd_shuffle_xor(rss, ushort(1));
        rss += simd_shuffle_xor(rss, ushort(2));
        rss += simd_shuffle_xor(rss, ushort(4));
        rss += simd_shuffle_xor(rss, ushort(8));
        const float rfac = min(1.0f, 8.0f / (sqrt(rss) + 1e-6f)) * tau;
        rp[tid] = rv * rfac;
    }
}

// K L2 clip + V parameterless RMSNorm + KV Cache Write (FP16 or FP8_E4M3)
// kv_cache_k, kv_cache_v: [max_slots, kv_stride, 8, 128] half (kv_fp8=0) or uchar (kv_fp8=1)
// grid (M, 8, 1), 128 threads
kernel void ink_kv_norm_store_f16(
    device const float* k_in   [[buffer(0)]],
    device const float* v_in   [[buffer(1)]],
    device uchar* k_cache      [[buffer(2)]],
    device uchar* v_cache      [[buffer(3)]],
    device const int* slot_ids [[buffer(4)]],
    device const int* pos_buf  [[buffer(5)]],
    constant int& is_swa       [[buffer(6)]],
    constant int& kv_stride    [[buffer(7)]],
    constant int& kv_fp8       [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    threadgroup float sh[4];
    const int m = int(tgp.x), kh = int(tgp.y);
    const int slot = slot_ids[m];
    const int pos = pos_buf[m];
    const int kpos = is_swa ? (pos % kv_stride) : pos;

    device const float* kp = k_in + ((size_t)m * INK_NKV + kh) * INK_HD;
    const float kv = kp[tid];
    const float kss = ops_tg_sum(kv * kv, sh, tid, 128);
    const float kfac = min(1.0f, 22.627416997969522f / (sqrt(kss) + 1e-6f));

    device const float* vp = v_in + ((size_t)m * INK_NKV + kh) * INK_HD;
    const float vv = vp[tid];
    const float vss = ops_tg_sum(vv * vv, sh, tid, 128);
    const float vfac = rsqrt(vss / float(INK_HD) + INK_RMS_EPS);

    const size_t dst_off = (((size_t)slot * kv_stride + kpos) * INK_NKV + kh) * INK_HD + tid;
    if (kv_fp8 != 0) {
        k_cache[dst_off] = ops_f32_to_fp8e4m3((kv * kfac) * (1.0f / INK_KV_FP8_KSCALE));
        v_cache[dst_off] = ops_f32_to_fp8e4m3((vv * vfac) * (1.0f / INK_KV_FP8_VSCALE));
    } else {
        ((device half*)k_cache)[dst_off] = half(kv * kfac);
        ((device half*)v_cache)[dst_off] = half(vv * vfac);
    }
}

// ============================================================================
// 5b. Fused QKVR-prep (Target A mega-fusion): one dispatch per visit replacing
//     ink_sconv4_multi(K) + ink_sconv4_multi(V) + ink_qr_clip_tau + ink_kv_norm_store_f16.
//     Bit-exactness contract (docs/inkling-optimization/qkvr-fusion-design.md):
//     every arithmetic expression, literal, reduction tree (ops_tg_sum: simd_sum ->
//     smem round-trip -> serial 0..3; R-head 4-step shuffle-xor), guard condition
//     and write-back ladder is copied verbatim from the unfused kernels. Fusion
//     removes only the b_k/b_v memory round-trip between sconv and norm/store.
//
//     Threadgroup decomposition per dispatch, grid = (slots*16 + M*24) TGs x 128 threads:
//       [0, slots*8)            K units: (si, kh) -> loops the slot's tokens ascending,
//                               per-lane sconv channel c = kh*128+tid, then clip+store
//                               in-register (per-slot sequential ownership -> no cross-TG
//                               hist hazard, loop body character-for-character the unfused one)
//       [slots*8, slots*16)     V units: same shape, RMSNorm instead of clip
//       [slots*16, ...)         QR units: (m, h) -> verbatim ink_qr_clip_tau body
//     M=1 single-slot decode: 8+8+24 = 40 TGs. No atomics, no cross-TG sync anywhere.
// ============================================================================
kernel void ink_qkvr_fused(
    device float* q_buf           [[buffer(0)]],   // [M, 24, 128] in-place
    device const float* q_scale   [[buffer(1)]],   // [24, 128]
    device float* r_buf           [[buffer(2)]],   // [M, 24, 16] in-place
    device const float* r_scale   [[buffer(3)]],   // [24, 16]
    device const int* pos_buf     [[buffer(4)]],   // [M]
    constant int& is_swa          [[buffer(5)]],
    device const float* xk_in     [[buffer(6)]],   // [M, 1024] raw K projection
    device const float* xv_in     [[buffer(7)]],   // [M, 1024] raw V projection
    device const float* k_static_w [[buffer(8)]],  // [1024, 4]
    device const float* v_static_w [[buffer(9)]],  // [1024, 4]
    device const float* kd_taps   [[buffer(10)]],  // [M, 8, 4] when has_dyn
    device const float* vd_taps   [[buffer(11)]],  // [M, 8, 4] when has_dyn
    constant int& has_dyn         [[buffer(12)]],
    device float* hist_k          [[buffer(13)]],  // [slots, 3, 1024]
    device float* hist_v          [[buffer(14)]],  // [slots, 3, 1024]
    device const int* active_slots [[buffer(15)]],
    device const int* slot_tok_off [[buffer(16)]],
    device const int* slot_tok_cnt [[buffer(17)]],
    device const int* slot_tok_idx [[buffer(18)]],
    device float* k_yout          [[buffer(19)]],  // [M, 1024] sconv output (mirror of b_k)
    device float* v_yout          [[buffer(20)]],  // [M, 1024] sconv output (mirror of b_v)
    device float* ring_k          [[buffer(21)]],
    device float* ring_v          [[buffer(22)]],
    constant int& save_ring       [[buffer(23)]],
    device uchar* k_cache         [[buffer(24)]],
    device uchar* v_cache         [[buffer(25)]],
    device const int* slot_ids    [[buffer(26)]],  // [M]
    constant int& kv_stride       [[buffer(27)]],
    constant int& kv_fp8          [[buffer(28)]],
    constant int& n_slots         [[buffer(29)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[4];
    const int u = int(tgp);
    const int nkvu = n_slots * 8;
    const int C = INK_NKV * INK_HD;  // 1024

    if (u < nkvu * 2) {
        // ---- K or V unit: per-(slot, kv-head) sequential-token sconv + norm + store ----
        const bool is_v = (u >= nkvu);
        const int uu = is_v ? (u - nkvu) : u;
        const int si = uu >> 3;
        const int kh = uu & 7;
        const int slot = active_slots[si];
        const int off = slot_tok_off[si];
        const int cnt = slot_tok_cnt[si];
        device const float* x_in = is_v ? xv_in : xk_in;
        device const float* static_w = is_v ? v_static_w : k_static_w;
        device const float* dyn_taps = is_v ? vd_taps : kd_taps;
        device float* hist_pool = is_v ? hist_v : hist_k;
        device float* y_out = is_v ? v_yout : k_yout;
        device float* ring_out = is_v ? ring_v : ring_k;
        device uchar* cache = is_v ? v_cache : k_cache;

        const int c = kh * INK_HD + int(tid);
        device float* h = hist_pool + (size_t)slot * 3 * C;
        float h0 = h[0 * C + c];  // t-3
        float h1 = h[1 * C + c];  // t-2
        float h2 = h[2 * C + c];  // t-1

        const float4 sw = *((device const float4*)(static_w + (size_t)c * 4));
        const float scale = has_dyn ? (1.0f / 3.0f) : 0.4472135954999579f;  // 1/sqrt(5)
        const int hd_idx = c >> 7;

        for (int k = 0; k < cnt; ++k) {
            const int m = slot_tok_idx[off + k];
            const float cur = x_in[(size_t)m * C + c];
            float acc = h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w;
            if (has_dyn) {
                const float4 dt = *((device const float4*)(dyn_taps + ((size_t)m * 8 + hd_idx) * 4));
                acc += cur * dt.x + h2 * dt.y + h1 * dt.z + h0 * dt.w;
            }
            const float yv = (cur + acc) * scale;
            y_out[(size_t)m * C + c] = yv;
            h0 = h1;
            h1 = h2;
            h2 = cur;
            if (save_ring && m < 32) {
                device float* rdst = ring_out + (size_t)m * 3 * C;
                rdst[0 * C + c] = h0;
                rdst[1 * C + c] = h1;
                rdst[2 * C + c] = h2;
            }

            // ---- per-token norm + cache store, input value kept in register (yv) ----
            const int mslot = slot_ids[m];
            const int pos = pos_buf[m];
            const int kpos = is_swa ? (pos % kv_stride) : pos;
            const size_t dst_off = (((size_t)mslot * kv_stride + kpos) * INK_NKV + kh) * INK_HD + tid;
            if (!is_v) {
                const float kv = yv;
                const float kss = ops_tg_sum(kv * kv, sh, tid, 128);
                const float kfac = min(1.0f, 22.627416997969522f / (sqrt(kss) + 1e-6f));
                if (kv_fp8 != 0) {
                    k_cache[dst_off] = ops_f32_to_fp8e4m3((kv * kfac) * (1.0f / INK_KV_FP8_KSCALE));
                } else {
                    ((device half*)cache)[dst_off] = half(kv * kfac);
                }
            } else {
                const float vv = yv;
                const float vss = ops_tg_sum(vv * vv, sh, tid, 128);
                const float vfac = rsqrt(vss / float(INK_HD) + INK_RMS_EPS);
                if (kv_fp8 != 0) {
                    cache[dst_off] = ops_f32_to_fp8e4m3((vv * vfac) * (1.0f / INK_KV_FP8_VSCALE));
                } else {
                    ((device half*)cache)[dst_off] = half(vv * vfac);
                }
            }
        }
        h[0 * C + c] = h0;
        h[1 * C + c] = h1;
        h[2 * C + c] = h2;
        return;
    }

    // ---- QR unit: verbatim ink_qr_clip_tau body ----
    const int uq = u - nkvu * 2;
    const int m = uq / INK_NH;
    const int hd = uq - m * INK_NH;
    const float tau = is_swa ? 1.0f : log_pos_tau(pos_buf[m]);

    device float* qp = q_buf + ((size_t)m * INK_NH + hd) * INK_HD;
    const float qv = qp[tid] * q_scale[hd * INK_HD + tid];
    const float qss = ops_tg_sum(qv * qv, sh, tid, 128);
    const float qfac = min(1.0f, 22.627416997969522f / (sqrt(qss) + 1e-6f)) * tau;
    qp[tid] = qv * qfac;

    if (tid < 16) {
        device float* rp = r_buf + ((size_t)m * INK_NH + hd) * INK_DREL;
        const float rv = rp[tid] * r_scale[hd * INK_DREL + tid];
        float rss = rv * rv;
        rss += simd_shuffle_xor(rss, ushort(1));
        rss += simd_shuffle_xor(rss, ushort(2));
        rss += simd_shuffle_xor(rss, ushort(4));
        rss += simd_shuffle_xor(rss, ushort(8));
        const float rfac = min(1.0f, 8.0f / (sqrt(rss) + 1e-6f)) * tau;
        rp[tid] = rv * rfac;
    }
}

// ============================================================================
// 5c. Fused QKVR-prep TREE flavor: replaces ink_sconv4_tree(K) + ink_sconv4_tree(V)
//     + ink_qr_clip_tau + ink_kv_store_tree_f16 with one dispatch per verify-visit.
//     Tree mode is non-destructive (no hist write-back; commit is a separate step), so
//     rows are embarrassingly parallel: grid = (M*40) TGs x 128 threads, one TG per
//     (row, unit): [0, M*8) K units, [M*8, M*16) V units, [M*16, M*40) QR units.
//     Tap resolution conditional chain copied verbatim from ink_sconv4_tree;
//     store copied verbatim from ink_kv_store_tree_f16 (f16 scratch, no cache write).
// ============================================================================
kernel void ink_qkvr_fused_tree(
    device float* q_buf           [[buffer(0)]],   // [M, 24, 128] in-place
    device const float* q_scale   [[buffer(1)]],   // [24, 128]
    device float* r_buf           [[buffer(2)]],   // [M, 24, 16] in-place
    device const float* r_scale   [[buffer(3)]],   // [24, 16]
    device const int* pos_buf     [[buffer(4)]],   // [M]
    constant int& is_swa          [[buffer(5)]],
    device const float* xk_in     [[buffer(6)]],   // [M, 1024] raw K projection
    device const float* xv_in     [[buffer(7)]],   // [M, 1024] raw V projection
    device const float* k_static_w [[buffer(8)]],  // [1024, 4]
    device const float* v_static_w [[buffer(9)]],  // [1024, 4]
    device const float* kd_taps   [[buffer(10)]],  // [M, 8, 4] when has_dyn
    device const float* vd_taps   [[buffer(11)]],  // [M, 8, 4] when has_dyn
    constant int& has_dyn         [[buffer(12)]],
    device const float* hist_k    [[buffer(13)]],  // [slots, 3, 1024] read-only here
    device const float* hist_v    [[buffer(14)]],
    device const int* parent_buf  [[buffer(15)]],  // [M]
    device float* raw_save_k      [[buffer(16)]],  // [32, 1024]
    device float* raw_save_v      [[buffer(17)]],  // [32, 1024]
    device float* k_yout          [[buffer(18)]],  // [M, 1024] sconv output mirror
    device float* v_yout          [[buffer(19)]],  // [M, 1024]
    device half* tree_k           [[buffer(20)]],  // [32, 8, 128] scratch
    device half* tree_v           [[buffer(21)]],  // [32, 8, 128] scratch
    constant int& slot            [[buffer(22)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[4];
    const int u = int(tgp);
    const int C = INK_NKV * INK_HD;  // 1024

    // per-row unit stride is fixed at 40: row = u/40, unit-in-row = u%40.
    const int m = u / 40;
    const int uu = u - m * 40;

    if (uu < 16) {
        // ---- K or V tree unit: verbatim ink_sconv4_tree tap logic + verbatim tree store ----
        const bool is_v = (uu >= 8);
        const int kh = uu & 7;
        device const float* x_in = is_v ? xv_in : xk_in;
        device const float* static_w = is_v ? v_static_w : k_static_w;
        device const float* dyn_taps = is_v ? vd_taps : kd_taps;
        device const float* hist_pool = is_v ? hist_v : hist_k;
        device float* raw_save = is_v ? raw_save_v : raw_save_k;
        device float* y_out = is_v ? v_yout : k_yout;
        device half* tree_out = is_v ? tree_v : tree_k;

        const int c = kh * INK_HD + int(tid);
        device const float* h = hist_pool + (size_t)slot * 3 * C;
        const int p1 = parent_buf[m];
        const int p2 = (p1 >= 0) ? parent_buf[p1] : -1;
        const int p3 = (p2 >= 0) ? parent_buf[p2] : -1;
        const float cur = x_in[(size_t)m * C + c];
        const float h2  = (p1 >= 0) ? x_in[(size_t)p1 * C + c] : h[2 * C + c];
        const float h1  = (p2 >= 0) ? x_in[(size_t)p2 * C + c] : ((p1 >= 0) ? h[2 * C + c] : h[1 * C + c]);
        const float h0  = (p3 >= 0) ? x_in[(size_t)p3 * C + c] : ((p2 >= 0) ? h[2 * C + c] : ((p1 >= 0) ? h[1 * C + c] : h[0 * C + c]));
        raw_save[(size_t)m * C + c] = cur;
        const float4 sw = *((device const float4*)(static_w + (size_t)c * 4));
        const float scale = has_dyn ? (1.0f / 3.0f) : 0.4472135954999579f;
        float acc = h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w;
        if (has_dyn) {
            const float4 dt = *((device const float4*)(dyn_taps + ((size_t)m * 8 + (c >> 7)) * 4));
            acc += cur * dt.x + h2 * dt.y + h1 * dt.z + h0 * dt.w;
        }
        const float yv = (cur + acc) * scale;
        y_out[(size_t)m * C + c] = yv;

        // ---- verbatim ink_kv_store_tree_f16 norm+store, input kept in register ----
        const size_t dst_off = ((size_t)m * INK_NKV + kh) * INK_HD + tid;
        if (!is_v) {
            const float kv = yv;
            const float kss = ops_tg_sum(kv * kv, sh, tid, 128);
            const float kfac = min(1.0f, 22.627416997969522f / (sqrt(kss) + 1e-6f));
            tree_out[dst_off] = half(kv * kfac);
        } else {
            const float vv = yv;
            const float vss = ops_tg_sum(vv * vv, sh, tid, 128);
            const float vfac = rsqrt(vss / float(INK_HD) + INK_RMS_EPS);
            tree_out[dst_off] = half(vv * vfac);
        }
        return;
    }

    // ---- QR unit: verbatim ink_qr_clip_tau body ----
    const int hd = uu - 16;
    const float tau = is_swa ? 1.0f : log_pos_tau(pos_buf[m]);

    device float* qp = q_buf + ((size_t)m * INK_NH + hd) * INK_HD;
    const float qv = qp[tid] * q_scale[hd * INK_HD + tid];
    const float qss = ops_tg_sum(qv * qv, sh, tid, 128);
    const float qfac = min(1.0f, 22.627416997969522f / (sqrt(qss) + 1e-6f)) * tau;
    qp[tid] = qv * qfac;

    if (tid < 16) {
        device float* rp = r_buf + ((size_t)m * INK_NH + hd) * INK_DREL;
        const float rv = rp[tid] * r_scale[hd * INK_DREL + tid];
        float rss = rv * rv;
        rss += simd_shuffle_xor(rss, ushort(1));
        rss += simd_shuffle_xor(rss, ushort(2));
        rss += simd_shuffle_xor(rss, ushort(4));
        rss += simd_shuffle_xor(rss, ushort(8));
        const float rfac = min(1.0f, 8.0f / (sqrt(rss) + 1e-6f)) * tau;
        rp[tid] = rv * rfac;
    }
}

// ============================================================================
// 6. Fused RelPos + Sink 24:8 GQA Flash Attention + Sigmoid Gate
//    Computes exact:
//      score(k) = dot(Q[m, h], K_cache[slot, kpos, h/3]) / sqrt(128) + dot(R[m, h], rel_proj_pad[:, min(pos-k, 1024)])
//      with per-query attention sink s_val = sinks[m, h] included in softmax denominator!
//      out[m, h, d] = (sum_k P(k) * V_cache[slot, kpos, h/3, d]) * sigmoid(gate[m, h, d])
//    Online Flash softmax over keys in blocks of 64!
//    grid (M, 24, 1), 128 threads (4 simdgroups, each thread holds 1 head_dim element d in 0..127 ->
//    Q[d] & O[d] stay in registers! 4 SGs collaborate over 32-key tiles via simd_sum!)
//    Wait: 1 thread per d=0..127 -> to compute dot(Q, K_j) across 128 dims, 128 threads = 4 SGs ->
//    Wait: even faster! 4 SGs (128 threads) = each SG computes 1 key at a time across 32 lanes (4 dims/lane)!
//    Let's compute the exact math:
//      4 SGs x 32 lanes = 128 threads. Each lane owns 4 head dims (d = 4*lane .. 4*lane+3).
//      Q[4] and O[4] stay in registers for ALL 4 SGs!
//      Each SG processes keys k = k0 + sg, k0 + sg + 4, ... in parallel (4 keys simultaneously per step!),
//      computes dot(Q, K) in 1 simd_sum (zero threadgroup barrier!), computes rel_bias = dot(R, rel_proj[:, dist])
//      in 16 FMAs, updates per-SG online softmax (m_sg, l_sg, o_sg[4]), and merges the 4 SGs ONCE at the end!
//    ZERO threadgroup barriers inside the entire K/V loop! Blazing fast on Apple Silicon M1-M5!
// ============================================================================
struct InkAttnArgs {
    int M;
    int is_swa;
    int swa_win;
    int rel_extent;
    int kv_stride;
    int kv_fp8;
    float scale;
    int pad;
};

kernel void ink_relpos_sink_gqa(
    device const float* q_buf        [[buffer(0)]],  // [M, 24, 128]
    device const float* r_buf        [[buffer(1)]],  // [M, 24, 16]
    device const half* rel_proj_t    [[buffer(2)]],  // [1025, 16] transposed half (L1-hot coalesced!)
    device const float* sinks_buf    [[buffer(3)]],  // [M, 24]
    device const float* gate_buf     [[buffer(4)]],  // [M, 24, 128]
    device const uchar* k_cache      [[buffer(5)]],  // [max_slots, kv_stride, 8, 128] half or fp8 (A.kv_fp8)
    device const uchar* v_cache      [[buffer(6)]],  // [max_slots, kv_stride, 8, 128] half or fp8 (A.kv_fp8)
    device const int* slot_ids       [[buffer(7)]],  // [M]
    device const int* pos_buf        [[buffer(8)]],  // [M]
    device float* attn_out           [[buffer(9)]],  // [M, 24, 128]
    constant InkAttnArgs& A          [[buffer(10)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
    threadgroup float sh_m[4];
    threadgroup float sh_l[4];
    threadgroup float sh_o[4 * INK_HD];
    threadgroup float sh_r[16];

    const int m = int(tgp.x), h = int(tgp.y);
    const int kh = h / 3;  // 24:8 GQA -> 3 Q heads per KV head
    const int slot = slot_ids[m];
    const int qpos = pos_buf[m];

    if (sg == 0 && lane < 16) {
        sh_r[lane] = r_buf[((size_t)m * INK_NH + h) * INK_DREL + lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Load Q[4] into registers (each lane handles dims 4*lane .. 4*lane+3)
    // fp8: fold the constant K dequant scale into Q once (linear in the dot product)
    const float q_sc = A.scale * (A.kv_fp8 ? INK_KV_FP8_KSCALE : 1.0f);
    const float v_sc = A.kv_fp8 ? INK_KV_FP8_VSCALE : 1.0f;
    const float4 qv = ((device const float4*)(q_buf + ((size_t)m * INK_NH + h) * INK_HD))[lane] * q_sc;
    const int k_start = A.is_swa ? max(0, qpos - A.swa_win + 1) : 0;
    const int k_end = qpos + 1;

    // Each SG maintains its own online softmax accumulator over its strided keys!
    // SG 0 seeds with the per-query attention sink (score = sinks_buf[m, h], V = 0)!
    float m_max = (sg == 0) ? sinks_buf[(size_t)m * INK_NH + h] : -1e30f;
    float l_sum = (sg == 0) ? 1.0f : 0.0f;
    float4 o_acc = float4(0.0f);

    const size_t slot_kv_base = (size_t)slot * A.kv_stride;

    for (int k = k_start + int(sg); k < k_end; k += 4) {
        const int kidx = A.is_swa ? (k % A.kv_stride) : k;
        const size_t kv_off = ((slot_kv_base + kidx) * INK_NKV + kh) * INK_HD;
        float4 kv, vv;
        if (A.kv_fp8) {
            kv = ops_fp8x4_to_f32(((device const uchar4*)(k_cache + kv_off))[lane]);
            vv = ops_fp8x4_to_f32(((device const uchar4*)(v_cache + kv_off))[lane]) * v_sc;
        } else {
            kv = float4(((device const half4*)((device const half*)k_cache + kv_off))[lane]);
            vv = float4(((device const half4*)((device const half*)v_cache + kv_off))[lane]);
        }
        float sc = simd_sum(dot(qv, kv));

        // RelPos bias: coalesced 32-byte L1-hot load from rel_proj_t[dist, 0..15]!
        const int dist = min(qpos - k, A.rel_extent);
        float rb = (lane < 16) ? (sh_r[lane] * float(rel_proj_t[(size_t)dist * 16 + lane])) : 0.0f;
        rb = simd_sum(rb);
        sc += rb;

        const float mn = max(m_max, sc);
        const float corr = exp(m_max - mn);
        const float p = exp(sc - mn);
        l_sum = l_sum * corr + p;
        m_max = mn;
        o_acc = o_acc * corr + p * vv;
    }

    // Merge 4 SGs via threadgroup memory (1 barrier total!)
    if (lane == 0) {
        sh_m[sg] = m_max;
        sh_l[sg] = l_sum;
    }
    *((threadgroup float4*)(sh_o + sg * INK_HD + lane * 4)) = o_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float gm = max(max(sh_m[0], sh_m[1]), max(sh_m[2], sh_m[3]));
        float gl = 0.0f;
        float4 go = float4(0.0f);
        for (int s = 0; s < 4; ++s) {
            const float w = exp(sh_m[s] - gm);
            gl += sh_l[s] * w;
            go += (*((threadgroup float4*)(sh_o + s * INK_HD + lane * 4))) * w;
        }
        const float4 out_v = go * (1.0f / gl);
        const float4 g_in = ((device const float4*)(gate_buf + ((size_t)m * INK_NH + h) * INK_HD))[lane];
        const float4 g_sig = 1.0f / (1.0f + exp(-g_in));
        ((device float4*)(attn_out + ((size_t)m * INK_NH + h) * INK_HD))[lane] = out_v * g_sig;
    }
}

// ============================================================================
// 6b. GQA-Grouped 3-Q-per-KV Split-K Flash-Decoding (S_PARTS = 8!)
//     - 3x LESS KV DRAM bandwidth (loads K & V ONCE for all 3 Q heads per KV head!)
//     - 8x MORE threadgroups (64 TGs for M=1, 512 TGs for M=8 -> saturates all 40 cores!)
//     - Cuts decode attention at P=1024/2048 by ~10-15x with exact FP32 online softmax!
// ============================================================================
kernel void ink_relpos_gqa_splitk(
    device const float* q_buf        [[buffer(0)]],  // [M, 24, 128]
    device const float* r_buf        [[buffer(1)]],  // [M, 24, 16]
    device const half* rel_proj_t    [[buffer(2)]],  // [1025, 16]
    device const uchar* k_cache      [[buffer(3)]],  // [max_slots, kv_stride, 8, 128] half or fp8 (A.kv_fp8)
    device const uchar* v_cache      [[buffer(4)]],  // [max_slots, kv_stride, 8, 128] half or fp8 (A.kv_fp8)
    device const int* slot_ids       [[buffer(5)]],  // [M]
    device const int* pos_buf        [[buffer(6)]],  // [M]
    device float* part_o             [[buffer(7)]],  // [M, 24, S_PARTS, 128]
    device float* part_ml            [[buffer(8)]],  // [M, 24, S_PARTS, 2]
    constant InkAttnArgs& A          [[buffer(9)]],
    uint3 tgp  [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
    constexpr int S_PARTS = 8;
    threadgroup float sh_m[3][4];
    threadgroup float sh_l[3][4];
    threadgroup float sh_o[3][4 * INK_HD];
    threadgroup float sh_r[3][16];

    const int m = int(tgp.x), kh = int(tgp.y), sp = int(tgp.z);
    const int h0 = kh * 3;
    const int slot = slot_ids[m];
    const int qpos = pos_buf[m];

    if (sg < 3 && lane < 16) {
        sh_r[sg][lane] = r_buf[((size_t)m * INK_NH + h0 + int(sg)) * INK_DREL + lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // fp8: fold the constant K dequant scale into Q once; V scale folds into o_acc on writeback
    const float q_sc = A.scale * (A.kv_fp8 ? INK_KV_FP8_KSCALE : 1.0f);
    const float v_sc = A.kv_fp8 ? INK_KV_FP8_VSCALE : 1.0f;
    const float4 q0 = ((device const float4*)(q_buf + ((size_t)m * INK_NH + h0 + 0) * INK_HD))[lane] * q_sc;
    const float4 q1 = ((device const float4*)(q_buf + ((size_t)m * INK_NH + h0 + 1) * INK_HD))[lane] * q_sc;
    const float4 q2 = ((device const float4*)(q_buf + ((size_t)m * INK_NH + h0 + 2) * INK_HD))[lane] * q_sc;

    const int k_lo = A.is_swa ? max(0, qpos - A.swa_win + 1) : 0;
    const int k_hi = qpos + 1;
    const int k_tot = k_hi - k_lo;
    const int chunk = (k_tot + S_PARTS - 1) / S_PARTS;
    const int p_start = k_lo + sp * chunk;
    const int p_end = min(k_hi, p_start + chunk);

    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f);

    const size_t slot_kv_base = (size_t)slot * A.kv_stride;
    for (int k = p_start + int(sg); k < p_end; k += 4) {
        const int kidx = A.is_swa ? (k % A.kv_stride) : k;
        const size_t kv_off = ((slot_kv_base + kidx) * INK_NKV + kh) * INK_HD;
        float4 kv, vv;
        if (A.kv_fp8) {
            kv = ops_fp8x4_to_f32(((device const uchar4*)(k_cache + kv_off))[lane]);
            vv = ops_fp8x4_to_f32(((device const uchar4*)(v_cache + kv_off))[lane]) * v_sc;
        } else {
            kv = float4(((device const half4*)((device const half*)k_cache + kv_off))[lane]);
            vv = float4(((device const half4*)((device const half*)v_cache + kv_off))[lane]);
        }
        const int dist = min(qpos - k, A.rel_extent);
        const float rp = (lane < 16) ? float(rel_proj_t[(size_t)dist * 16 + lane]) : 0.0f;

        {
            const float sc = simd_sum(dot(q0, kv)) + simd_sum((lane < 16) ? (sh_r[0][lane] * rp) : 0.0f);
            const float mn = max(m0, sc);
            const float corr = exp(m0 - mn);
            const float p = exp(sc - mn);
            l0 = l0 * corr + p; m0 = mn; o0 = o0 * corr + p * vv;
        }
        {
            const float sc = simd_sum(dot(q1, kv)) + simd_sum((lane < 16) ? (sh_r[1][lane] * rp) : 0.0f);
            const float mn = max(m1, sc);
            const float corr = exp(m1 - mn);
            const float p = exp(sc - mn);
            l1 = l1 * corr + p; m1 = mn; o1 = o1 * corr + p * vv;
        }
        {
            const float sc = simd_sum(dot(q2, kv)) + simd_sum((lane < 16) ? (sh_r[2][lane] * rp) : 0.0f);
            const float mn = max(m2, sc);
            const float corr = exp(m2 - mn);
            const float p = exp(sc - mn);
            l2 = l2 * corr + p; m2 = mn; o2 = o2 * corr + p * vv;
        }
    }

    if (lane == 0) {
        sh_m[0][sg] = m0; sh_l[0][sg] = l0;
        sh_m[1][sg] = m1; sh_l[1][sg] = l1;
        sh_m[2][sg] = m2; sh_l[2][sg] = l2;
    }
    *((threadgroup float4*)(sh_o[0] + sg * INK_HD + lane * 4)) = o0;
    *((threadgroup float4*)(sh_o[1] + sg * INK_HD + lane * 4)) = o1;
    *((threadgroup float4*)(sh_o[2] + sg * INK_HD + lane * 4)) = o2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3 of the 4 SGs each reduce 1 Q head in parallel!
    if (sg < 3) {
        const int qi = int(sg);
        const int h = h0 + qi;
        const float gm = max(max(sh_m[qi][0], sh_m[qi][1]), max(sh_m[qi][2], sh_m[qi][3]));
        float gl = 0.0f;
        float4 go = float4(0.0f);
        if (gm > -1e29f) {
            for (int s = 0; s < 4; ++s) {
                const float w = (sh_m[qi][s] > -1e29f) ? exp(sh_m[qi][s] - gm) : 0.0f;
                gl += sh_l[qi][s] * w;
                go += (*((threadgroup float4*)(sh_o[qi] + s * INK_HD + lane * 4))) * w;
            }
        }
        const size_t pidx = ((size_t)m * INK_NH + h) * S_PARTS + sp;
        ((device float4*)(part_o + pidx * INK_HD))[lane] = go;
        if (lane == 0) {
            part_ml[pidx * 2 + 0] = gm;
            part_ml[pidx * 2 + 1] = gl;
        }
    }
}

// ============================================================================
// LoopBridge KV fold (research/loopbridge-port/fold_ref.py mathematical contract)
//
// Fires once per slot at the prefill -> decode boundary (see ink_metal_runner.h).
// For the two in-loop GLOBAL layers (physical L11/L17) the decode-pass-k KV rows of
// the prompt range are rebuilt from all three prefill passes:
//     out_k = in[j(k)] + sum_p in[p] @ delta[k][off][slot(p)]
// with tail pairing j(k) = k + 1 for m=3/n=2 and slot(p) = max_m - m_cur + p (= p here).
// Every output row depends ONLY on the same row of the three input passes, so the fold
// is row-local: inputs are staged into threadgroup memory BEFORE any write, which makes
// the in-place overwrite of the pass-0/pass-1 slots race-free. Buffers are pre-offset on
// the host to the [slot] slice; row r is at (r * INK_NKV + h) * INK_HD.
//
// Weight tensors are transposed at load time to [k][off][p][h][i][o] (innermost = output
// channel), so each thread streams its own contiguous weight column. fp16 cache storage,
// fp32 accumulation, fp16 store (tolerances per golden_meta.json).
//
// grid.x = ceil(fold_rows / rows_per_tg)  grid.y = INK_NKV (one head per TG row)  128 threads
// ============================================================================
kernel void ink_kfold_loop(
    device half* kc0   [[buffer(0)]],   // K cache pass-0 slice [rows, INK_NKV, INK_HD]
    device half* kc1   [[buffer(1)]],   // K cache pass-1 slice
    device half* kc2   [[buffer(2)]],   // K cache pass-2 slice
    device half* vc0   [[buffer(3)]],
    device half* vc1   [[buffer(4)]],
    device half* vc2   [[buffer(5)]],
    device const float* wkT  [[buffer(6)]],   // [2][2][3][INK_NKV][INK_HD in][INK_HD out] transposed
    device const float* wvT  [[buffer(7)]],   // same layout
    constant int& rows_total [[buffer(8)]],
    constant int& rows_per_tg [[buffer(9)]],
    constant int& off_idx    [[buffer(10)]],  // 0 = L11, 1 = L17
    threadgroup float* tgm   [[threadgroup(0)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int h = int(tgp.y);
    // staging layout: [kv 0/1][pass 0..2][i 0..127]
    threadgroup float* xk = tgm;                        // 3 * INK_HD
    threadgroup float* xv = tgm + 3 * INK_HD;           // 3 * INK_HD
    const int r0 = int(tgp.x) * rows_per_tg;
    const int r1 = min(rows_total, r0 + rows_per_tg);
    for (int rr = r0; rr < r1; ++rr) {
        const size_t row_off = ((size_t)rr * INK_NKV + h) * INK_HD;
        for (int p = 0; p < 3; ++p) {
            device half* kb = (p == 0) ? kc0 : ((p == 1) ? kc1 : kc2);
            device half* vb = (p == 0) ? vc0 : ((p == 1) ? vc1 : vc2);
            xk[p * INK_HD + tid] = float(kb[row_off + tid]);
            xv[p * INK_HD + tid] = float(vb[row_off + tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = 0; k < 2; ++k) {
            // wkT index: (((k*2 + off_idx)*3 + p)*INK_NKV + h)*INK_HD*INK_HD + i*INK_HD + o(=tid)
            const size_t wk0 = (((size_t)(k * 2 + off_idx) * 3) * INK_NKV + h) * (INK_HD * INK_HD) + tid;
            const size_t wv0 = wk0;
            float ak = 0.0f, av = 0.0f;
            for (int p = 0; p < 3; ++p) {
                const size_t wp = wk0 + (size_t)p * INK_NKV * INK_HD * INK_HD;
                const size_t wpv = wv0 + (size_t)p * INK_NKV * INK_HD * INK_HD;
                for (int i = 0; i < INK_HD; ++i) {
                    ak += xk[p * INK_HD + i] * wkT[wp + (size_t)i * INK_HD];
                    av += xv[p * INK_HD + i] * wvT[wpv + (size_t)i * INK_HD];
                }
            }
            const int j = k + 1;   // tail pairing j(k) = m - n + k = 3 - 2 + k
            const half ok = half(xk[j * INK_HD + tid] + ak);
            const half ov = half(xv[j * INK_HD + tid] + av);
            device half* kdst = (k == 0) ? kc0 : kc1;
            device half* vdst = (k == 0) ? vc0 : vc1;
            kdst[row_off + tid] = ok;
            vdst[row_off + tid] = ov;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Post-loop coda global (physical L23): ONE shared KV copy across passes (the coda layers
// run once per step). The fold applies the k_post map in place; row-local dependency +
// threadgroup staging makes the in-place update race-free, same as ink_kfold_loop.
// k_post/v_post are transposed at load time to [h][i][o].
kernel void ink_kfold_post(
    device half* kc         [[buffer(0)]],   // K cache slice [rows, INK_NKV, INK_HD]
    device half* vc         [[buffer(1)]],
    device const float* wkT [[buffer(2)]],   // [INK_NKV][INK_HD in][INK_HD out] transposed
    device const float* wvT [[buffer(3)]],
    constant int& rows_total [[buffer(4)]],
    constant int& rows_per_tg [[buffer(5)]],
    threadgroup float* tgm  [[threadgroup(0)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int h = int(tgp.y);
    threadgroup float* xk = tgm;              // INK_HD
    threadgroup float* xv = tgm + INK_HD;     // INK_HD
    const int r0 = int(tgp.x) * rows_per_tg;
    const int r1 = min(rows_total, r0 + rows_per_tg);
    for (int rr = r0; rr < r1; ++rr) {
        const size_t row_off = ((size_t)rr * INK_NKV + h) * INK_HD;
        xk[tid] = float(kc[row_off + tid]);
        xv[tid] = float(vc[row_off + tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const size_t w0 = (size_t)h * INK_HD * INK_HD + tid;
        float ak = 0.0f, av = 0.0f;
        for (int i = 0; i < INK_HD; ++i) {
            ak += xk[i] * wkT[w0 + (size_t)i * INK_HD];
            av += xv[i] * wvT[w0 + (size_t)i * INK_HD];
        }
        kc[row_off + tid] = half(xk[tid] + ak);
        vc[row_off + tid] = half(xv[tid] + av);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// LoopBridge decode-time LoRA / delta kernels (Cut-2)
//
// All adapters are zero-init fp32 deltas added to projection outputs at decode steps
// (refs/loopbridge/inkling/model.py ToggleLoRALinear / ToggleRouterDelta semantics):
//   out += (B @ (A @ x))   with fp32 math end to end.
// A generic two-stage GEMV pair covers every injection site:
//   ink_lb_gemv_a: z = A @ x      (K in, nrows out; A rows padded to lane groups)
//   ink_lb_gemv_b: out += B @ z   (or = B @ z when accum == 0)
// Router delta reuses gemv_a with accum=1 (logits += x @ ΔW, ΔW rows padded).
//
// GEMV layout: one row per lane-group of 32 lanes, 8 rows per threadgroup (256 threads).
// Weights are row-major fp32 with rows padded to 128 columns for stage A (the padding is
// multiplied by zeros the host writes into x-pad... simpler: rows are NOT padded; lane
// strides the full K with a tail guard).
// ============================================================================

// z[row] (+)= dot(x[0..K-1], A[row, 0..K-1])   for row in [0, nrows), per batch token m.
// grid.x = ceil(nrows / 8) TGs of 256 threads; grid.y = M (one token per TG row).
kernel void ink_lb_gemv_a(
    device const float* x     [[buffer(0)]],   // [M, K] fp32 (token stride = x_stride)
    device const float* wA    [[buffer(1)]],   // [nrows, K] fp32 row-major
    device float* z           [[buffer(2)]],   // [M, z_stride] fp32
    constant int& K           [[buffer(3)]],
    constant int& nrows       [[buffer(4)]],
    constant int& x_stride    [[buffer(5)]],
    constant int& accum       [[buffer(6)]],
    constant int& z_stride    [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int m = int(tgp.y);
    const int rows_per_tg = 8;
    const int lane_row = int(tid >> 5);          // 0..7
    const int lane = int(tid & 31u);
    const int row = int(tgp.x) * rows_per_tg + lane_row;
    if (row >= nrows) return;
    device const float* xp = x + (size_t)m * x_stride;
    device const float* wp = wA + (size_t)row * K;
    float acc = 0.0f;
    for (int i = lane; i < K; i += 32) acc = fma(xp[i], wp[i], acc);
    const float tot = simd_sum(acc);
    if (lane == 0) {
        device float* zp = z + (size_t)m * z_stride + row;
        if (accum) *zp += tot; else *zp = tot;
    }
}

// Message-gate down_proj LoRA delta (refs ToggleLoRALinear on gate.down_proj, rank 16):
//   gate_out[g] += Bg @ (Ag @ cat)   for g in [0, ngates), all batch rows.
// cat rows are strided per gate: x = xbase + m * xm_stride + g * xg_stride floats,
// out rows likewise. One dispatch corrects all gates of one kind family.
// grid.x = 4 TGs (one per gate x row-class); grid.y = M; 256 threads.
kernel void ink_lb_gate_delta(
    device const float* xbase [[buffer(0)]],   // concat inputs [M, ngates, xg_stride] fp32 view
    device const float* wA    [[buffer(1)]],   // [ngates][16, 4608] fp32
    device const float* wB    [[buffer(2)]],   // [ngates][64, 16] fp32
    device float* out         [[buffer(3)]],   // gate outputs [M, ngates, og_stride]
    constant int& xm_stride   [[buffer(4)]],
    constant int& xg_stride   [[buffer(5)]],
    constant int& om_stride   [[buffer(6)]],
    constant int& og_stride   [[buffer(7)]],
    constant int& ngates      [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    threadgroup float* tgm    [[threadgroup(0)]]) {
    const int m = int(tgp.y);
    const int g = int(tgp.x);
    if (g >= ngates) return;
    device const float* x = xbase + (size_t)m * xm_stride + (size_t)g * xg_stride;
    device const float* A = wA + (size_t)g * 16 * 4608;
    device const float* B = wB + (size_t)g * 64 * 16;
    // stage A: z[0..15] = A @ x — one row per 16 threads (z row r <- threads [r*16, r*16+16)),
    // each thread covers 4608/16 = 288 inputs, simd-pairwise reduce across the 16.
    threadgroup float* zsh = tgm;   // 16 floats
    const int zrow = int(tid >> 4);        // 0..15
    const int zlane = int(tid & 15u);
    if (zrow < 16) {
        float acc = 0.0f;
        device const float* ap = A + (size_t)zrow * 4608;
        for (int i = zlane; i < 4608; i += 16) acc = fma(x[i], ap[i], acc);
        // reduce across the 16 lanes of this z-row half-simdgroup
        acc += simd_shuffle_xor(acc, 8);
        acc += simd_shuffle_xor(acc, 4);
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 1);
        if (zlane == 0) zsh[zrow] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // stage B: out rows 0..63 — 64 rows x 16 taps; 4 rows per 64-thread quarter group
    const int brow = int(tid >> 2);        // 0..63 rows, 4 lanes each
    const int blane = int(tid & 3u);
    if (brow < 64) {
        float acc = 0.0f;
        device const float* bp = B + (size_t)brow * 16;
        for (int i = blane; i < 16; i += 4) acc = fma(zsh[i], bp[i], acc);
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 1);
        if (blane == 0) out[(size_t)m * om_stride + (size_t)g * og_stride + brow] += acc;
    }
}

// ============================================================================
// Fused pre-attention LoRA for one layer visit (Inkling-2-Mini fixed contract):
// families q/k/v (rank 128, K=2304) + o.gate_proj (rank 128) + rel bias (rank 16).
// Inputs: q/g/rel read in_q; k reads in_k; v reads in_v (SWA-no-message layers share one
// input buffer — the host passes the same pointer thrice in that case).
//
// Stage-A layout of the z scratch per token: [640] floats = q[0:128) k[128:256)
// v[256:384) g[384:512) r[512:640) (rel rows 512..527 real, 528..639 stay zero so the
// padded stage-B columns contribute exact zeros).
// Weight blobs (per layer, fp32, contiguous rows):
//   wA rows 0..527   = [qa(128); ka(128); va(128); ga(128); ra(16)] x K=2304
//   wB rows 0..8575  = [qb(3072); kb(1024); vb(1024); gb(3072); rb(16)] x K=128 padded
// ============================================================================
kernel void ink_lb_pre_a(
    device const float* xq    [[buffer(0)]],   // [M, 2304]
    device const float* xk    [[buffer(1)]],
    device const float* xv    [[buffer(2)]],
    device const float* wA    [[buffer(3)]],   // [528, 2304] fp32 (this layer's slice)
    device float* z           [[buffer(4)]],   // [M, 768] fp32 scratch
    constant int& x_stride    [[buffer(5)]],   // in3 row stride in floats (= M*2304)
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int m = int(tgp.y);
    const int lane_row = int(tid >> 5);
    const int lane = int(tid & 31u);
    const int row = int(tgp.x) * 8 + lane_row;   // z row in [0, 528)
    if (row >= 528) return;
    device const float* x;
    if (row < 128)       x = xq;
    else if (row < 256)  x = xk;
    else if (row < 384)  x = xv;
    else                 x = xq;   // gate + rel read the q input
    x += (size_t)m * x_stride;
    device const float* wp = wA + (size_t)row * 2304;
    float acc = 0.0f;
    for (int i = lane; i < 2304; i += 32) acc = fma(x[i], wp[i], acc);
    const float tot = simd_sum(acc);
    if (lane == 0) z[(size_t)m * 768 + row] = tot;
}

// out += B @ z for all pre-attention projection outputs in ONE dispatch.
// Output row table (8576 rows): q 0..3071 (->q), k 3072..4095 (->k_raw), v 4096..5119
// (->v_raw), gate 5120..8191 (->gate_attn), rel 8192..8575 (->r, 384 rows).
kernel void ink_lb_pre_b(
    device const float* z     [[buffer(0)]],   // [M, 768]
    device const float* wB    [[buffer(1)]],   // [8576, 128] fp32 (this layer's slice)
    device float* out_q       [[buffer(2)]],   // [M, 3072]
    device float* out_k       [[buffer(3)]],   // [M, 1024]
    device float* out_v       [[buffer(4)]],   // [M, 1024]
    device float* out_g       [[buffer(5)]],   // [M, 3072]
    device float* out_r       [[buffer(6)]],   // [M, 384]
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int m = int(tgp.y);
    const int lane_row = int(tid >> 5);
    const int lane = int(tid & 31u);
    const int row = int(tgp.x) * 8 + lane_row;
    if (row >= 8576) return;
    device const float* zp = z + (size_t)m * 768;
    int zbase;
    device float* op;
    int orow;
    int ostride;
    if (row < 3072)       { zbase = 0;   op = out_q; orow = row;        ostride = 3072; }
    else if (row < 4096)  { zbase = 128; op = out_k; orow = row - 3072; ostride = 1024; }
    else if (row < 5120)  { zbase = 256; op = out_v; orow = row - 4096; ostride = 1024; }
    else if (row < 8192)  { zbase = 384; op = out_g; orow = row - 5120; ostride = 3072; }
    else                  { zbase = 512; op = out_r; orow = row - 8192; ostride = 384; }
    device const float* wp = wB + (size_t)row * 128;
    float acc = 0.0f;
    for (int i = lane; i < 128; i += 32) acc = fma(zp[zbase + i], wp[i], acc);
    const float tot = simd_sum(acc);
    if (lane == 0) op[(size_t)m * ostride + orow] += tot;
}

// Merge S_PARTS=8 splits + exact deferred attention sink + sigmoid(gate)
// grid (M, 24, 1), 128 threads
kernel void ink_relpos_gqa_splitk_reduce(
    device const float* part_o    [[buffer(0)]],  // [M, 24, 8, 128]
    device const float* part_ml   [[buffer(1)]],  // [M, 24, 8, 2]
    device const float* sinks_buf [[buffer(2)]],  // [M, 24]
    device const float* gate_buf  [[buffer(3)]],  // [M, 24, 128]
    device float* attn_out        [[buffer(4)]],  // [M, 24, 128]
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    constexpr int S_PARTS = 8;
    const int m = int(tgp.x), h = int(tgp.y);
    const size_t base = ((size_t)m * INK_NH + h) * S_PARTS;

    float gm = sinks_buf[(size_t)m * INK_NH + h];
    for (int sp = 0; sp < S_PARTS; ++sp) {
        const float pm = part_ml[(base + sp) * 2 + 0];
        gm = max(gm, pm);
    }
    float gl = exp(sinks_buf[(size_t)m * INK_NH + h] - gm);
    float acc = 0.0f;
    for (int sp = 0; sp < S_PARTS; ++sp) {
        const float pm = part_ml[(base + sp) * 2 + 0];
        const float pl = part_ml[(base + sp) * 2 + 1];
        if (pl > 0.0f && pm > -1e29f) {
            const float w = exp(pm - gm);
            gl += pl * w;
            acc = fma(part_o[(base + sp) * INK_HD + tid], w, acc);
        }
    }
    const size_t out_off = ((size_t)m * INK_NH + h) * INK_HD + tid;
    const float g = gate_buf[out_off];
    attn_out[out_off] = (acc / gl) * (1.0f / (1.0f + exp(-g)));
}

// ============================================================================
// 6d. DEBUG-ONLY attention-probability tap (INK_ATTN_TAP, cross-pass correlation)
//     Recomputes the EXACT relpos+sink softmax scoring of ink_relpos_sink_gqa for
//     one (row, head) per threadgroup and writes the normalized per-position
//     probabilities to a host-readable buffer, indexed by ring slot (k % swa_ring).
//     Weights are never materialized by the production flash kernels, so this is a
//     separate reference path: reads K twice-plus, no V, gated to M <= 8 rows.
//     Used ONLY for offline measurement (GLM-style cross-pass index reuse probe).
//     NOT a production dispatch: do not wire into hot paths without a cost audit.
// grid (M, 24, 1), 128 threads (4 simdgroups, keys strided by sg over 4 groups)
// ============================================================================
kernel void ink_attn_tap_ref(
    device const float* q_buf        [[buffer(0)]],  // [M, 24, 128] post-clip Q
    device const float* r_buf        [[buffer(1)]],  // [M, 24, 16] post-clip rel vec
    device const half* rel_proj_t    [[buffer(2)]],  // [1025, 16] half, per-layer offset applied by host
    device const float* sinks_buf    [[buffer(3)]],  // [M, 24]
    device const uchar* k_cache      [[buffer(4)]],  // [max_slots, kv_stride, 8, 128] half or fp8 (A.kv_fp8)
    device const int* slot_ids       [[buffer(5)]],  // [M]
    device const int* pos_buf        [[buffer(6)]],  // [M]
    device float* tap_out            [[buffer(7)]],  // [slot, row_cap, 24, swa_ring] fp32 probs (zero-filled gaps)
    device float* tap_sink           [[buffer(8)]],  // [slot, row_cap, 24] fp32 sink masses
    constant InkAttnArgs& A          [[buffer(9)]],
    constant int& tap_slot           [[buffer(10)]], // tap buffer slot index (row_cap fixed at 8)
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
    threadgroup float sh_m[4];
    threadgroup float sh_l[4];
    threadgroup float sh_r[16];

    const int m = int(tgp.x), h = int(tgp.y);
    const int kh = h / 3;  // 24:8 GQA
    const int slot = slot_ids[m];
    const int qpos = pos_buf[m];

    if (sg == 0 && lane < 16) {
        sh_r[lane] = r_buf[((size_t)m * INK_NH + h) * INK_DREL + lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float q_sc = A.scale * (A.kv_fp8 ? INK_KV_FP8_KSCALE : 1.0f);
    const float4 qv = ((device const float4*)(q_buf + ((size_t)m * INK_NH + h) * INK_HD))[lane] * q_sc;
    const int k_start = A.is_swa ? max(0, qpos - A.swa_win + 1) : 0;
    const int k_end = qpos + 1;
    const size_t slot_kv_base = (size_t)slot * A.kv_stride;

    // score of key k, identical to ink_relpos_sink_gqa / ink_relpos_gqa_splitk
    auto score_of = [&](int k) -> float {
        const int kidx = A.is_swa ? (k % A.kv_stride) : k;
        const size_t kv_off = ((slot_kv_base + kidx) * INK_NKV + kh) * INK_HD;
        const float4 kv = A.kv_fp8 ? ops_fp8x4_to_f32(((device const uchar4*)(k_cache + kv_off))[lane])
                                   : float4(((device const half4*)((device const half*)k_cache + kv_off))[lane]);
        float sc = simd_sum(dot(qv, kv));
        const int dist = min(qpos - k, A.rel_extent);
        float rb = (lane < 16) ? (sh_r[lane] * float(rel_proj_t[(size_t)dist * 16 + lane])) : 0.0f;
        sc += simd_sum(rb);
        return sc;
    };

    // Pass 1: per-SG partial max, merge across the 4 simdgroups
    float pm = -1e30f;
    for (int k = k_start + int(sg); k < k_end; k += 4) pm = max(pm, score_of(k));
    if (lane == 0) sh_m[sg] = pm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gm = max(max(sh_m[0], sh_m[1]), max(sh_m[2], sh_m[3]));

    // Pass 2: per-SG partial sum exp(sc - gm), merge, then fold in the sink
    float pl = 0.0f;
    for (int k = k_start + int(sg); k < k_end; k += 4) pl += exp(score_of(k) - gm);
    if (lane == 0) sh_l[sg] = pl;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gl = sh_l[0] + sh_l[1] + sh_l[2] + sh_l[3];
    const float sink_logit = sinks_buf[(size_t)m * INK_NH + h];
    gl += exp(sink_logit - gm);
    const float inv = 1.0f / gl;

    // Pass 3: recompute logits once more and write normalized probabilities,
    // indexed by ring slot (k % swa_ring). Slots OUTSIDE the current window are
    // zeroed so a short-window row never inherits stale mass from a longer one
    // (the host reuses the same buffer across forwards). Writing (p > 0 ? p : 0)
    // for slot-valid keys first, then zero-filling the rest of the ring row.
    // tap_out row stride = INK_NH * swa_ring; swa_ring is encoded in A.pad by the host.
    const int ring = A.pad;
    const size_t out_base = (((size_t)tap_slot * 8u + (size_t)m) * INK_NH + (size_t)h) * (size_t)ring;
    for (int k = k_start + int(sg); k < k_end; k += 4) {
        const float p = exp(score_of(k) - gm) * inv;
        if (lane == 0) tap_out[out_base + (size_t)((uint)k % (uint)ring)] = (p == p) ? p : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        // zero-fill ring slots no valid key covers (cooperative across the threadgroup)
        const int lo = k_start, hi = k_end;
        const int tid = int(sg) * 32 + int(lane);
        for (int ks = tid; ks < ring; ks += 128) {
            // a ring slot ks is covered iff some valid key k in [lo, hi) maps to it mod ring;
            // since hi - lo <= swa_win <= ring, coverage is exactly k in [lo,hi) residues.
            bool covered = false;
            // window width <= ring => at most one valid key per slot; test the two neighbors cheaply
            // by checking whether ks is hit by any k in [lo, hi): k = lo + ((ks - lo) mod ring), then in-range?
            int k = lo + (int)(((uint)(ks - lo)) % (uint)ring);
            if (k >= lo && k < hi) covered = true;
            if (!covered) tap_out[out_base + (size_t)ks] = 0.0f;
        }
    }
    if (sg == 0 && lane == 0) {
        tap_sink[((size_t)tap_slot * 8u + (size_t)m) * INK_NH + (size_t)h] = exp(sink_logit - gm) * inv;
    }
}

// ============================================================================
// 7. Exact F32 Top-8 / 128 Sigmoid Router (bias used for selection ONLY!)
//    r_logits [M, 128] F32, r_bias [128] F32 -> topk_idx [M, 8], topk_w [M, 8]
//    grid (M, 1, 1), 128 threads
// ============================================================================
kernel void ink_router_topk8(
    device const float* r_logits [[buffer(0)]],
    device const float* r_bias   [[buffer(1)]],
    device int* topk_idx         [[buffer(2)]],
    device float* topk_w         [[buffer(3)]],
    constant float& route_scale  [[buffer(4)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh_prob[128];
    threadgroup float sh_score[128];

    const float p = 1.0f / (1.0f + exp(-r_logits[(size_t)m * 128 + tid]));
    const float sc = p + r_bias[tid];
    sh_prob[tid] = isfinite(p) ? p : 0.0f;
    sh_score[tid] = isfinite(sc) ? sc : -1e29f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        int sel[8];
        float pw[8];
        float sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            int bi = -1;
            float bs = -1e30f;
            for (int e = 0; e < 128; ++e) {
                const float s = sh_score[e];
                if (s > bs) {
                    bs = s;
                    bi = e;
                }
            }
            if (bi < 0) bi = k;
            sel[k] = bi;
            pw[k] = sh_prob[bi];
            sum += pw[k];
            sh_score[bi] = -1e30f;
        }
        const float inv = route_scale / (sum + 1e-20f);
        for (int k = 0; k < 8; ++k) {
            topk_idx[(size_t)m * 8 + k] = sel[k];
            topk_w[(size_t)m * 8 + k] = pw[k] * inv;
        }
    }
}

// Fused M==1 Router Top-8 + MoE Plan — eliminates 48 ink_moe_plan dispatches & 48 barriers!
kernel void ink_router_topk8_plan_m1(
    device const float* r_logits [[buffer(0)]],
    device const float* r_bias   [[buffer(1)]],
    device int* topk_idx         [[buffer(2)]],
    device float* topk_w         [[buffer(3)]],
    device int* uexp             [[buffer(4)]],
    device int* uoff             [[buffer(5)]],
    device int* ucnt             [[buffer(6)]],
    device int* pair_list        [[buffer(7)]],
    device uint* meta            [[buffer(8)]],
    constant float& route_scale  [[buffer(9)]],
    device atomic_uint* done     [[buffer(10)]],  // fused gu+dn worker counters + park slots (zeroed here)
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh_prob[128];
    threadgroup float sh_score[128];
    const float p = 1.0f / (1.0f + exp(-r_logits[tid]));
    const float sc = p + r_bias[tid];
    sh_prob[tid] = isfinite(p) ? p : 0.0f;
    sh_score[tid] = isfinite(sc) ? sc : -1e29f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int sel[8]; float pw[8]; float sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            int bi = -1; float bs = -1e30f;
            for (int e = 0; e < 128; ++e) if (sh_score[e] > bs) { bs = sh_score[e]; bi = e; }
            if (bi < 0) bi = k;
            sel[k] = bi; pw[k] = sh_prob[bi]; sum += pw[k]; sh_score[bi] = -1e30f;
        }
        const float inv = route_scale / (sum + 1e-20f);
        for (int k = 0; k < 8; ++k) {
            topk_idx[k] = sel[k];
            topk_w[k] = pw[k] * inv;
            uexp[k] = sel[k];
            uoff[k] = k;
            ucnt[k] = 1;
            pair_list[k] = k;
        }
        meta[0] = 8u; meta[1] = 8u;
        meta[2] = 144u; meta[3] = 8u; meta[4] = 1u;   // 8-row/TG (mx8 gu, sk/gen)
        meta[5] = 72u;  meta[6] = 8u; meta[7] = 1u;   // 16-row/TG (sf4 gu, mx8 dn)
        meta[8] = 36u;  meta[9] = 8u; meta[10] = 1u;  // mm tiles / 32-pair/TG
        meta[11] = 36u; meta[12] = 8u; meta[13] = 1u; // 32-pair/TG (sf4 dn)
        meta[14] = 9u;  meta[15] = 8u; meta[16] = 1u; // 128-col/TG MMA gu (ink_moe_gu_sk23_mma)
        meta[17] = 9u;  meta[18] = 8u; meta[19] = 1u; // 256-col/TG MMA dn (ink_moe_dn_sk23_mma)
        meta[20] = 18u; meta[21] = 8u; meta[22] = 1u; // sparse column gu, 2 K-parts x 128-col TG (INK_MOE_SPARSE)
        meta[23] = 9u;  meta[24] = 8u; meta[25] = 1u; // sparse fixed-order gu reduce
        meta[26] = 8u;  // sparse hpart pair stride: M=1 decode has exactly 8 pairs
    }
    for (uint i = tid; i < 9504u; i += 128u)   // 132 counters + park[128*72] slots (#megakernel v2)
        atomic_store_explicit(&done[i], 0u, memory_order_relaxed);
}

// ============================================================================
// 8. Output Softcap 30.0 * tanh(z / 30.0) + Deterministic First-Max GPU Argmax
// ============================================================================
kernel void ink_softcap_f32(
    device float* logits [[buffer(0)]],
    constant int& total  [[buffer(1)]],
    constant float& cap  [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (int(gid) < total) {
        const float inv = 1.0f / cap;
        logits[gid] = cap * tanh(clamp(logits[gid] * inv, -15.0f, 15.0f));
    }
}

// Deterministic first-max argmax per row m in [0..M-1], V = 200058
// grid (M, 1, 1), 256 threads
kernel void ink_argmax_rows(
    device const float* logits [[buffer(0)]],
    device int* out_ids        [[buffer(1)]],
    constant int& V            [[buffer(2)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh_v[256];
    threadgroup int sh_i[256];
    device const float* row = logits + (size_t)m * V;
    float bv = -1e30f;
    int bi = 0;
    for (int i = int(tid); i < V; i += 256) {
        const float v = row[i];
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    sh_v[tid] = bv;
    sh_i[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            const float v1 = sh_v[tid + s];
            const int i1 = sh_i[tid + s];
            if (v1 > sh_v[tid] || (v1 == sh_v[tid] && i1 < sh_i[tid])) {
                sh_v[tid] = v1;
                sh_i[tid] = i1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out_ids[m] = sh_i[0];
}

// Deterministic first-max argmax + top-1 softmax probability (with softcap applied
// inside the exponential, matching ink_softcap_f32 semantics). grid (M,1,1), 256 threads.
kernel void ink_argmax_prob(
    device const float* logits [[buffer(0)]],
    device int* out_ids        [[buffer(1)]],
    device float* out_prob     [[buffer(2)]],
    constant int& V            [[buffer(3)]],
    constant float& cap        [[buffer(4)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh_v[256];
    threadgroup int sh_i[256];
    device const float* row = logits + (size_t)m * V;
    float bv = -1e30f;
    int bi = 0;
    for (int i = int(tid); i < V; i += 256) {
        const float v = row[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    sh_v[tid] = bv; sh_i[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            const float v1 = sh_v[tid + s];
            const int i1 = sh_i[tid + s];
            if (v1 > sh_v[tid] || (v1 == sh_v[tid] && i1 < sh_i[tid])) {
                sh_v[tid] = v1; sh_i[tid] = i1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = 1.0f / cap;
    const float captop = cap * tanh(clamp(sh_v[0] * inv, -15.0f, 15.0f));
    float ssum = 0.0f;
    for (int i = int(tid); i < V; i += 256) {
        const float z = cap * tanh(clamp(row[i] * inv, -15.0f, 15.0f));
        ssum += exp(z - captop);
    }
    sh_v[tid] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) sh_v[tid] += sh_v[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) { out_ids[m] = sh_i[0]; out_prob[m] = 1.0f / sh_v[0]; }
}

// ============================================================================
// 9. Exact top-128 candidate extraction (port of CUDA ink_topk.cuh, #6779).
//    key = (order-preserving 32-bit image of the logit) << 32 | (0xFFFFFFFF - id);
//    largest key is the best candidate. NaN gets key 0 (rejected before sampling anyway).
//    pass1: grid (128 slices, rows): bitonic-sort 2048 keys per slice, keep 128
//    merge: groups of `m` sorted lists -> one sorted list of 128 per group
// ============================================================================

#define INK_TOPK_CAND 128
#define INK_TOPK_SLICES 128
#define INK_TOPK_SORTN 2048
#define INK_TOPK_THREADS 256

static inline ulong ink_topk_key(float v, int idx) {
    if (v != v) return 0ul;
    if (v == 0.0f) v = as_type<float>(0u);
    uint b = as_type<uint>(v);
    b ^= (b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return ((ulong)b << 32) | (ulong)(0xFFFFFFFFu - (uint)idx);
}

// bitonic sort of INK_TOPK_SORTN keys in threadgroup memory, largest first
static inline void ink_topk_sort2048(threadgroup ulong* a, uint tid) {
    for (int k = 2; k <= INK_TOPK_SORTN; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (uint i = tid; i < INK_TOPK_SORTN; i += INK_TOPK_THREADS) {
                const uint ixj = i ^ (uint)j;
                if (ixj > i) {
                    const ulong x = a[i], y = a[ixj];
                    const bool desc = ((i & (uint)k) == 0u);
                    if (desc ? (x < y) : (x > y)) { a[i] = y; a[ixj] = x; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void ink_topk_pass1(
    device const float* logits [[buffer(0)]],
    device ulong* out          [[buffer(1)]],
    device int* fin            [[buffer(2)]],
    constant int& V            [[buffer(3)]],
    uint2 tg2  [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]) {
    const uint slice = tg2.x, row = tg2.y;
    threadgroup ulong s_key[INK_TOPK_SORTN];
    const int S = (V + INK_TOPK_SLICES - 1) / INK_TOPK_SLICES;
    const int base = int(slice) * S;
    device const float* r = logits + (size_t)row * V;
    int bad = 0;
    for (uint i = tid; i < INK_TOPK_SORTN; i += INK_TOPK_THREADS) {
        const int g = base + int(i);
        ulong key = 0ul;
        if (int(i) < S && g < V) {
            const float v = r[g];
            key = ink_topk_key(v, g);
            if (g % 67 == 0 && !(v == v && abs(v) != INFINITY)) bad = 1;
        }
        s_key[i] = key;
    }
    if (bad) atomic_fetch_and_explicit((device atomic_int*)&fin[row], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ink_topk_sort2048(s_key, tid);
    device ulong* o = out + ((size_t)row * INK_TOPK_SLICES + slice) * INK_TOPK_CAND;
    for (uint i = tid; i < INK_TOPK_CAND; i += INK_TOPK_THREADS) o[i] = s_key[i];
}

// merge `m` sorted lists of 128 keys into one sorted list of 128 per group.
// grid (groups, rows), 256 threads.
kernel void ink_topk_merge(
    device const ulong* in   [[buffer(0)]],
    device ulong* out        [[buffer(1)]],
    constant int& lists      [[buffer(2)]],
    constant int& m          [[buffer(3)]],
    constant int& groups     [[buffer(4)]],
    uint2 tg2  [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint g = tg2.x, row = tg2.y;
    threadgroup ulong s_key[INK_TOPK_SORTN];
    device const ulong* src = in + ((size_t)row * (uint)lists + (size_t)g * (uint)m) * INK_TOPK_CAND;
    const uint n = (uint)m * INK_TOPK_CAND;
    for (uint i = tid; i < INK_TOPK_SORTN; i += INK_TOPK_THREADS) s_key[i] = (i < n) ? src[i] : 0ul;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ink_topk_sort2048(s_key, tid);
    device ulong* o = out + ((size_t)row * (uint)groups + g) * INK_TOPK_CAND;
    for (uint i = tid; i < INK_TOPK_CAND; i += INK_TOPK_THREADS) o[i] = s_key[i];
}

// ============================================================================
// 9. Exact Multi-Branch Tree Verification Kernels (0.00000 KLD, M <= 32 nodes!)
//    - Non-destructive tree ShortConv (walks parent[m] 3 ancestor hops, saves raw x_in)
//    - Non-destructive tree KV store + 3-Q-per-KV Split-K Tree Flash-Decoding
//    - Concurrent O(1) GPU commit of winning accepted path[0..L-1] into KV & ShortConv!
// ============================================================================

// Tree 4-tap ShortConv for K/V (or general C): reads hist_pool[slot] + parent[m] ancestors in parallel!
// grid (M, ceil(C/256), 1), 256 threads
kernel void ink_sconv4_tree(
    device const float* x_in     [[buffer(0)]],
    device const float* static_w [[buffer(1)]],
    device const float* dyn_taps [[buffer(2)]],
    device const float* hist_pool [[buffer(3)]],
    device const int* parent_buf [[buffer(4)]],
    device float* raw_save       [[buffer(5)]],  // [32, C]
    device float* y_out          [[buffer(6)]],
    constant int& slot           [[buffer(7)]],
    constant int& C              [[buffer(8)]],
    constant int& has_dyn        [[buffer(9)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int m = int(tgp.x);
    const int c = int(tgp.y) * 256 + int(tid);
    if (c >= C) return;
    device const float* h = hist_pool + (size_t)slot * 3 * C;
    const int p1 = parent_buf[m];
    const int p2 = (p1 >= 0) ? parent_buf[p1] : -1;
    const int p3 = (p2 >= 0) ? parent_buf[p2] : -1;
    const float cur = x_in[(size_t)m * C + c];
    const float h2  = (p1 >= 0) ? x_in[(size_t)p1 * C + c] : h[2 * C + c];
    const float h1  = (p2 >= 0) ? x_in[(size_t)p2 * C + c] : ((p1 >= 0) ? h[2 * C + c] : h[1 * C + c]);
    const float h0  = (p3 >= 0) ? x_in[(size_t)p3 * C + c] : ((p2 >= 0) ? h[2 * C + c] : ((p1 >= 0) ? h[1 * C + c] : h[0 * C + c]));
    raw_save[(size_t)m * C + c] = cur;
    const float4 sw = *((device const float4*)(static_w + (size_t)c * 4));
    const float scale = has_dyn ? (1.0f / 3.0f) : 0.4472135954999579f;
    float acc = h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w;
    if (has_dyn) {
        const float4 dt = *((device const float4*)(dyn_taps + ((size_t)m * 8 + (c >> 7)) * 4));
        acc += cur * dt.x + h2 * dt.y + h1 * dt.z + h0 * dt.w;
    }
    y_out[(size_t)m * C + c] = (cur + acc) * scale;
}

// Fused Tree attn_sconv + residual/block update (grid (M, 9, 1), 256 threads)
kernel void ink_sconv4_attn_res_tree(
    device const float* x_in     [[buffer(0)]],
    device const float* static_w [[buffer(1)]],
    device const float* hist_pool [[buffer(2)]],
    device const int* parent_buf [[buffer(3)]],
    device float* raw_save       [[buffer(4)]],
    device float* cur_buf        [[buffer(5)]],
    device float* block_dst      [[buffer(6)]],
    constant int& slot           [[buffer(7)]],
    constant int& save_block     [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int m = int(tgp.x);
    const int c = int(tgp.y) * 256 + int(tid);
    if (c >= INK_D) return;
    device const float* h = hist_pool + (size_t)slot * 3 * INK_D;
    const int p1 = parent_buf[m];
    const int p2 = (p1 >= 0) ? parent_buf[p1] : -1;
    const int p3 = (p2 >= 0) ? parent_buf[p2] : -1;
    const size_t idx = (size_t)m * INK_D + c;
    const float cur = x_in[idx];
    const float h2  = (p1 >= 0) ? x_in[(size_t)p1 * INK_D + c] : h[2 * INK_D + c];
    const float h1  = (p2 >= 0) ? x_in[(size_t)p2 * INK_D + c] : ((p1 >= 0) ? h[2 * INK_D + c] : h[1 * INK_D + c]);
    const float h0  = (p3 >= 0) ? x_in[(size_t)p3 * INK_D + c] : ((p2 >= 0) ? h[2 * INK_D + c] : ((p1 >= 0) ? h[1 * INK_D + c] : h[0 * INK_D + c]));
    raw_save[idx] = cur;
    const float4 sw = *((device const float4*)(static_w + (size_t)c * 4));
    const float y = (cur + h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w) * 0.4472135954999579f;
    if (save_block) {
        block_dst[idx] = cur_buf[idx];
        cur_buf[idx] = y;
    } else {
        cur_buf[idx] += y;
    }
}

// Fused Tree mlp_sconv + residual add (reads b_moe_raw [M, 2304], grid (M, 9, 1), 256 threads)
kernel void ink_sconv4_mlp_add_tree(
    device const float* x_in     [[buffer(0)]],
    device const float* static_w [[buffer(1)]],
    device const float* hist_pool [[buffer(2)]],
    device const int* parent_buf [[buffer(3)]],
    device float* raw_save       [[buffer(4)]],
    device float* cur_buf        [[buffer(5)]],
    constant int& slot           [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int m = int(tgp.x);
    const int c = int(tgp.y) * 256 + int(tid);
    if (c >= INK_D) return;
    device const float* h = hist_pool + (size_t)slot * 3 * INK_D;
    const int p1 = parent_buf[m];
    const int p2 = (p1 >= 0) ? parent_buf[p1] : -1;
    const int p3 = (p2 >= 0) ? parent_buf[p2] : -1;
    const size_t idx = (size_t)m * INK_D + c;
    const float cur = x_in[idx];
    const float h2  = (p1 >= 0) ? x_in[(size_t)p1 * INK_D + c] : h[2 * INK_D + c];
    const float h1  = (p2 >= 0) ? x_in[(size_t)p2 * INK_D + c] : ((p1 >= 0) ? h[2 * INK_D + c] : h[1 * INK_D + c]);
    const float h0  = (p3 >= 0) ? x_in[(size_t)p3 * INK_D + c] : ((p2 >= 0) ? h[2 * INK_D + c] : ((p1 >= 0) ? h[1 * INK_D + c] : h[0 * INK_D + c]));
    raw_save[idx] = cur;
    const float4 sw = *((device const float4*)(static_w + (size_t)c * 4));
    const float y = (cur + h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w) * 0.4472135954999579f;
    cur_buf[idx] += y;
}

// Commit winning path[0..L-1] into ShortConv hist_pool[slot] (grid (ceil(C/256), 1, 1), 256 threads)
kernel void ink_sconv4_tree_commit(
    device const float* raw_save [[buffer(0)]],  // [32, C]
    device float* hist_pool      [[buffer(1)]],  // [max_slots, 3, C]
    device const int* path_ids   [[buffer(2)]],  // [L]
    constant int& slot           [[buffer(3)]],
    constant int& L              [[buffer(4)]],
    constant int& C              [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    const int c = int(gid);
    if (c >= C) return;
    device float* h = hist_pool + (size_t)slot * 3 * C;
    const float o1 = h[1 * C + c], o2 = h[2 * C + c];
    if (L >= 3) {
        h[0 * C + c] = raw_save[(size_t)path_ids[L - 3] * C + c];
        h[1 * C + c] = raw_save[(size_t)path_ids[L - 2] * C + c];
        h[2 * C + c] = raw_save[(size_t)path_ids[L - 1] * C + c];
    } else if (L == 2) {
        h[0 * C + c] = o2;
        h[1 * C + c] = raw_save[(size_t)path_ids[0] * C + c];
        h[2 * C + c] = raw_save[(size_t)path_ids[1] * C + c];
    } else {
        h[0 * C + c] = o1;
        h[1 * C + c] = o2;
        h[2 * C + c] = raw_save[(size_t)path_ids[0] * C + c];
    }
}

// Store tree K (L2 clip) + V (RMSNorm) into scratch tree_k/v [32, 8, 128] FP16 (grid (M, 8, 1), 128 threads)
kernel void ink_kv_store_tree_f16(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device half* tree_k      [[buffer(2)]],
    device half* tree_v      [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    threadgroup float sh[4];
    const int m = int(tgp.x), kh = int(tgp.y);
    device const float* kp = k_in + ((size_t)m * INK_NKV + kh) * INK_HD;
    const float kv = kp[tid];
    const float kss = ops_tg_sum(kv * kv, sh, tid, 128);
    const float kfac = min(1.0f, 22.627416997969522f / (sqrt(kss) + 1e-6f));

    device const float* vp = v_in + ((size_t)m * INK_NKV + kh) * INK_HD;
    const float vv = vp[tid];
    const float vss = ops_tg_sum(vv * vv, sh, tid, 128);
    const float vfac = rsqrt(vss / float(INK_HD) + INK_RMS_EPS);

    const size_t dst_off = ((size_t)m * INK_NKV + kh) * INK_HD + tid;
    tree_k[dst_off] = half(kv * kfac);
    tree_v[dst_off] = half(vv * vfac);
}

// Commit winning path[0..L-1] from tree_k/v into kv_k/v[slot, kpos(anchor_pos + i)] (grid (L, 8, 1), 128 threads)
// kv_fp8=1: destination cache is FP8_E4M3 uchar rows; tree scratch stays FP16 and is
// requantized on commit. The double rounding (fp16 then fp8) differs from the direct
// fp32->fp8 store path by at most the fp16 rounding error (~0.05%), negligible against
// the fp8 quantization error itself (~3%).
kernel void ink_kv_tree_commit_f16(
    device const half* tree_k  [[buffer(0)]],
    device const half* tree_v  [[buffer(1)]],
    device uchar* k_cache      [[buffer(2)]],
    device uchar* v_cache      [[buffer(3)]],
    device const int* path_ids [[buffer(4)]],
    constant int& slot         [[buffer(5)]],
    constant int& anchor_pos   [[buffer(6)]],
    constant int& is_swa       [[buffer(7)]],
    constant int& kv_stride    [[buffer(8)]],
    constant int& kv_fp8       [[buffer(9)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]) {
    const int i = int(tgp.x), kh = int(tgp.y);
    const int node = path_ids[i];
    const int pos = anchor_pos + i;
    const int kpos = is_swa ? (pos % kv_stride) : pos;
    const size_t src_off = ((size_t)node * INK_NKV + kh) * INK_HD + tid;
    const size_t dst_off = (((size_t)slot * kv_stride + kpos) * INK_NKV + kh) * INK_HD + tid;
    if (kv_fp8 != 0) {
        k_cache[dst_off] = ops_f32_to_fp8e4m3(float(tree_k[src_off]) * (1.0f / INK_KV_FP8_KSCALE));
        v_cache[dst_off] = ops_f32_to_fp8e4m3(float(tree_v[src_off]) * (1.0f / INK_KV_FP8_VSCALE));
    } else {
        ((device half*)k_cache)[dst_off] = tree_k[src_off];
        ((device half*)v_cache)[dst_off] = tree_v[src_off];
    }
}

struct InkTreeAttnArgs {
    int M;
    int slot;
    int anchor_pos;
    int is_swa;
    int swa_win;
    int rel_extent;
    int kv_stride;
    int kv_fp8;   // 0 = main cache FP16, 1 = main cache FP8_E4M3 (tree scratch stays FP16)
    float scale;
    int pad2;
};

// 3-Q-per-KV Split-K Tree Flash-Decoding (S_PARTS = 8): exact prefix [< anchor_pos] + masked tree ancestors!
// Reduced via existing ink_relpos_gqa_splitk_reduce! grid (M, 8, 8), 128 threads
kernel void ink_relpos_tree_gqa_splitk(
    device const float* q_buf     [[buffer(0)]],
    device const float* r_buf     [[buffer(1)]],
    device const half* rel_proj_t [[buffer(2)]],
    device const uchar* k_cache   [[buffer(3)]],  // main cache: half or fp8 (A.kv_fp8)
    device const uchar* v_cache   [[buffer(4)]],  // main cache: half or fp8 (A.kv_fp8)
    device const half* tree_k     [[buffer(5)]],
    device const half* tree_v     [[buffer(6)]],
    device const int* pos_buf     [[buffer(7)]],
    device const uint* anc_mask   [[buffer(8)]],
    device float* part_o          [[buffer(9)]],
    device float* part_ml         [[buffer(10)]],
    constant InkTreeAttnArgs& A   [[buffer(11)]],
    uint3 tgp  [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
    constexpr int S_PARTS = 8;
    threadgroup float sh_m[3][4];
    threadgroup float sh_l[3][4];
    threadgroup float sh_o[3][4 * INK_HD];
    threadgroup float sh_r[3][16];

    const int m = int(tgp.x), kh = int(tgp.y), sp = int(tgp.z);
    const int h0 = kh * 3;
    const int qpos = pos_buf[m];

    if (sg < 3 && lane < 16) {
        sh_r[sg][lane] = r_buf[((size_t)m * INK_NH + h0 + int(sg)) * INK_DREL + lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 q0 = ((device const float4*)(q_buf + ((size_t)m * INK_NH + h0 + 0) * INK_HD))[lane] * A.scale;
    const float4 q1 = ((device const float4*)(q_buf + ((size_t)m * INK_NH + h0 + 1) * INK_HD))[lane] * A.scale;
    const float4 q2 = ((device const float4*)(q_buf + ((size_t)m * INK_NH + h0 + 2) * INK_HD))[lane] * A.scale;

    const int k_lo = A.is_swa ? max(0, qpos - A.swa_win + 1) : 0;
    const int k_hi = A.anchor_pos;
    const int k_tot = max(0, k_hi - k_lo);
    const int chunk = (k_tot + S_PARTS - 1) / S_PARTS;
    const int p_start = k_lo + sp * chunk;
    const int p_end = min(k_hi, p_start + chunk);

    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f);

    const size_t slot_kv_base = (size_t)A.slot * A.kv_stride;
    for (int k = p_start + int(sg); k < p_end; k += 4) {
        const int kidx = A.is_swa ? (k % A.kv_stride) : k;
        const size_t kv_off = ((slot_kv_base + kidx) * INK_NKV + kh) * INK_HD;
        float4 kv, vv;
        if (A.kv_fp8) {
            kv = ops_fp8x4_to_f32(((device const uchar4*)(k_cache + kv_off))[lane]) * INK_KV_FP8_KSCALE;
            vv = ops_fp8x4_to_f32(((device const uchar4*)(v_cache + kv_off))[lane]) * INK_KV_FP8_VSCALE;
        } else {
            kv = float4(((device const half4*)((device const half*)k_cache + kv_off))[lane]);
            vv = float4(((device const half4*)((device const half*)v_cache + kv_off))[lane]);
        }
        const int dist = min(qpos - k, A.rel_extent);
        const float rp = (lane < 16) ? float(rel_proj_t[(size_t)dist * 16 + lane]) : 0.0f;
        {
            const float sc = simd_sum(dot(q0, kv)) + simd_sum((lane < 16) ? (sh_r[0][lane] * rp) : 0.0f);
            const float mn = max(m0, sc); const float corr = exp(m0 - mn); const float p = exp(sc - mn);
            l0 = l0 * corr + p; m0 = mn; o0 = o0 * corr + p * vv;
        }
        {
            const float sc = simd_sum(dot(q1, kv)) + simd_sum((lane < 16) ? (sh_r[1][lane] * rp) : 0.0f);
            const float mn = max(m1, sc); const float corr = exp(m1 - mn); const float p = exp(sc - mn);
            l1 = l1 * corr + p; m1 = mn; o1 = o1 * corr + p * vv;
        }
        {
            const float sc = simd_sum(dot(q2, kv)) + simd_sum((lane < 16) ? (sh_r[2][lane] * rp) : 0.0f);
            const float mn = max(m2, sc); const float corr = exp(m2 - mn); const float p = exp(sc - mn);
            l2 = l2 * corr + p; m2 = mn; o2 = o2 * corr + p * vv;
        }
    }

    // Split 0 also scores the <= 8 tree ancestor keys (exact path from root to node m!)
    if (sp == 0) {
        int anc[8];
        int n_anc = 0;
        uint bm = anc_mask[m];
        while (bm != 0u && n_anc < 8) {
            const int j = int(ctz(bm));
            anc[n_anc++] = j;
            bm &= (bm - 1u);
        }
        for (int ai = int(sg); ai < n_anc; ai += 4) {
            const int j = anc[ai];
            const size_t toff = ((size_t)j * INK_NKV + kh) * INK_HD;
            const float4 kv = float4(((device const half4*)(tree_k + toff))[lane]);
            const float4 vv = float4(((device const half4*)(tree_v + toff))[lane]);
            const int dist = min(qpos - pos_buf[j], A.rel_extent);
            const float rp = (lane < 16) ? float(rel_proj_t[(size_t)dist * 16 + lane]) : 0.0f;
            {
                const float sc = simd_sum(dot(q0, kv)) + simd_sum((lane < 16) ? (sh_r[0][lane] * rp) : 0.0f);
                const float mn = max(m0, sc); const float corr = exp(m0 - mn); const float p = exp(sc - mn);
                l0 = l0 * corr + p; m0 = mn; o0 = o0 * corr + p * vv;
            }
            {
                const float sc = simd_sum(dot(q1, kv)) + simd_sum((lane < 16) ? (sh_r[1][lane] * rp) : 0.0f);
                const float mn = max(m1, sc); const float corr = exp(m1 - mn); const float p = exp(sc - mn);
                l1 = l1 * corr + p; m1 = mn; o1 = o1 * corr + p * vv;
            }
            {
                const float sc = simd_sum(dot(q2, kv)) + simd_sum((lane < 16) ? (sh_r[2][lane] * rp) : 0.0f);
                const float mn = max(m2, sc); const float corr = exp(m2 - mn); const float p = exp(sc - mn);
                l2 = l2 * corr + p; m2 = mn; o2 = o2 * corr + p * vv;
            }
        }
    }

    if (lane == 0) {
        sh_m[0][sg] = m0; sh_l[0][sg] = l0;
        sh_m[1][sg] = m1; sh_l[1][sg] = l1;
        sh_m[2][sg] = m2; sh_l[2][sg] = l2;
    }
    *((threadgroup float4*)(sh_o[0] + sg * INK_HD + lane * 4)) = o0;
    *((threadgroup float4*)(sh_o[1] + sg * INK_HD + lane * 4)) = o1;
    *((threadgroup float4*)(sh_o[2] + sg * INK_HD + lane * 4)) = o2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 3) {
        const int qi = int(sg);
        const int h = h0 + qi;
        const float gm = max(max(sh_m[qi][0], sh_m[qi][1]), max(sh_m[qi][2], sh_m[qi][3]));
        float gl = 0.0f;
        float4 go = float4(0.0f);
        if (gm > -1e29f) {
            for (int s = 0; s < 4; ++s) {
                const float w = (sh_m[qi][s] > -1e29f) ? exp(sh_m[qi][s] - gm) : 0.0f;
                gl += sh_l[qi][s] * w;
                go += (*((threadgroup float4*)(sh_o[qi] + s * INK_HD + lane * 4))) * w;
            }
        }
        const size_t pidx = ((size_t)m * INK_NH + h) * S_PARTS + sp;
        ((device float4*)(part_o + pidx * INK_HD))[lane] = go;
        if (lane == 0) {
            part_ml[pidx * 2 + 0] = gm;
            part_ml[pidx * 2 + 1] = gl;
        }
    }
}


// ============================================================================
// loom-zeroshot probe (INK_ZSLOOM): zero-training vertical-information injection.
// Design: docs/inkling-optimization/research/loom-zeroshot-probe-design.md
// Registry layout (fp32): reg[slot][pass][ll][head][128], entity = the PRE-injection
// attention output slice of that layer's own visit in the CURRENT step. Injection for
// layer ll reads the nearest upstream entity (ll-1, same pass) at a router-free source
// head (fixed middle or deterministic-uniform) and adds alpha * T(entity) onto the
// GATED attention output pre-o_proj — gate-output-side injection, never a bypass.
// ============================================================================

// One threadgroup per (row m, head h), 128 threads: copy this visit's gated attention
// output slice into the entity registry. Rows masked out for their slot (multi-row
// same-slot steps keep only the max-position writer) skip the store.
kernel void ink_zsloom_write(
    device const float* attn_out  [[buffer(0)]],   // [M, 24, 128]
    device float*       reg       [[buffer(1)]],   // [max_slots, 3, 12, 24, 128]
    device const int*   slot_ids  [[buffer(2)]],   // [M]
    device const int*   wmask     [[buffer(3)]],   // [M] 1 = this row is its slot's writer
    constant int&       pass_idx  [[buffer(4)]],
    constant int&       ll        [[buffer(5)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]) {
    const int m = int(tgp.x), h = int(tgp.y);
    if (!wmask[m]) return;
    const int slot = slot_ids[m];
    device float* dst = reg + ((((size_t)slot * 3u + (uint)pass_idx) * 12u + (uint)ll) * 24u + (uint)h) * 128u;
    dst[tid] = attn_out[((size_t)m * 24u + (uint)h) * 128u + tid];
}

struct InkZsloomArgs {
    int pass_idx;
    int ll;          // current loop-core layer (1..11 injects; 0 is never dispatched)
    int mode;        // 1 identity, 2 scalar, 3 rmsnorm
    int pick;        // 0 middle head 12, 1 deterministic-uniform per (pos, pass, ll, hq)
    float alpha;     // already mode-adjusted host-side (identity == 1.0)
};

// One threadgroup per (row m, query head h): read the entity of layer ll-1 at the picked
// source head, transform per mode, and accumulate alpha * T(e) onto attn_out pre-o_proj.
kernel void ink_zsloom_inject(
    device float*       attn_out  [[buffer(0)]],   // [M, 24, 128] read-modify-write
    device const float* reg       [[buffer(1)]],
    device const int*   slot_ids  [[buffer(2)]],
    device const int*   pos_buf   [[buffer(3)]],
    constant InkZsloomArgs& A     [[buffer(4)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
    threadgroup float sh[4];
    const int m = int(tgp.x), h = int(tgp.y);
    const int slot = slot_ids[m];
    int sh_src = 12;
    if (A.pick == 1) {
        uint x = (uint)pos_buf[m] * 2654435761u ^ (uint)A.pass_idx * 40503u ^ (uint)A.ll * 101u ^ (uint)h * 37u;
        x ^= x >> 16;
        x *= 2246822519u;
        x ^= x >> 13;
        x *= 3266489917u;
        x ^= x >> 16;
        sh_src = int(x % 24u);
    }
    device const float* src = reg + ((((size_t)slot * 3u + (uint)A.pass_idx) * 12u + (uint)(A.ll - 1)) * 24u + (uint)sh_src) * 128u;
    const float e = src[tid];
    float fac = A.alpha;
    if (A.mode == 3) {
        // rmsnorm: fp32 threadgroup sum in the canonical ops order, eps 1e-6, rsqrt
        const float ss = ops_tg_sum(e * e, sh, tid, 128);
        fac = A.alpha * rsqrt(ss / 128.0f + 1e-6f);
    }
    attn_out[((size_t)m * 24u + (uint)h) * 128u + tid] += e * fac;
}
