// ink_metal_runner.h - High-speed Single-Command-Buffer 48-Visit Metal Runner for Inkling-2-Mini
// Features:
//   - Single command-buffer encoding across all 48 virtual visits (cx.run_graph)
//   - Full support for SQ-20 (SF4+MX8+BF16), SQ-15 (SF4+S3/4/5_K+Q8_ROW+S6_K), SQ-10 (S2/3_K+SF4+Q8_ROW+S6_K)
//   - Continuous multi-request batching for c = 1, 4, 8, 32, 64 concurrent slots
//   - Persistent 100% on-GPU DSpark 3-layer Block-8 Recurrent Markov speculative drafter (0 host syncs across 7 steps!)
//   - Native Metal Vision ViT (Inkling-2-Mini-Vision.strata)
//   - Exact greedy & speculative verification parity + selfcheck
// 100% MIT clean-room implementation.
#pragma once

#include <zstd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#include "ink_metal_common.h"
#include "ink_metal_vision.h"
#include "../ink_batch.h"
#include "../ink_vsl.h"
#include "../ink_timeline.h"
#include "../ink_zsloom.h"

namespace ink_metal {

// Per-tensor constant FP8 KV scales — must stay in sync with INK_KV_FP8_KSCALE/VSCALE
// in ink_metal_ops.metal / INK_MPP_KV_FP8_* in ink_metal_mpp.metal.
constexpr float kFp8KvKScale = 22.627416997969522f / 448.0f;
constexpr float kFp8KvVScale = 11.313708498984761f / 448.0f;

inline bool InkMetalModel::read_section0_json(int fd, uint64_t off, uint64_t len, std::string& out, std::string& err) {
    if (len == 0) { out.clear(); return true; }
    std::vector<uint8_t> raw(len);
    if (::pread(fd, raw.data(), len, (off_t)off) != (ssize_t)len) {
        err = "short read on Section 0 manifest";
        return false;
    }
    unsigned long long rsize = ZSTD_getFrameContentSize(raw.data(), raw.size());
    if (rsize == ZSTD_CONTENTSIZE_ERROR) {
        out.assign(reinterpret_cast<const char*>(raw.data()), raw.size());
        return true;
    }
    if (rsize != ZSTD_CONTENTSIZE_UNKNOWN) {
        out.resize((size_t)rsize);
        size_t d = ZSTD_decompress(out.data(), out.size(), raw.data(), raw.size());
        if (ZSTD_isError(d)) { err = std::string("zstd: ") + ZSTD_getErrorName(d); return false; }
        out.resize(d);
        return true;
    }
    ZSTD_DCtx* dctx = ZSTD_createDCtx();
    ZSTD_inBuffer in_b{raw.data(), raw.size(), 0};
    std::vector<char> chunk(1 << 20);
    out.clear();
    while (in_b.pos < in_b.size) {
        ZSTD_outBuffer out_b{chunk.data(), chunk.size(), 0};
        size_t ret = ZSTD_decompressStream(dctx, &out_b, &in_b);
        if (ZSTD_isError(ret)) {
            err = std::string("zstd stream: ") + ZSTD_getErrorName(ret);
            ZSTD_freeDCtx(dctx);
            return false;
        }
        out.append(chunk.data(), out_b.pos);
    }
    ZSTD_freeDCtx(dctx);
    return true;
}

struct InkBatchStep {
    int M = 0;                          // total tokens across all active slots in this batch
    std::vector<int32_t> slot_ids;      // [M]
    std::vector<int32_t> pos;           // [M]
    std::vector<int32_t> tok_ids;       // [M]
    std::vector<uint8_t> is_img;        // [M] (optional, 1 = use img_embeds)
    std::vector<float> img_embeds;      // [M * 2304] (when any is_img == 1)
    bool capture_taps = false;          // capture visits [5, 23, 41, 48] into DSpark context KV + f_rnn
    bool compute_logits = true;         // compute final unembed + softcap(30.0)
    int logits_last_only_idx = -1;      // >= 0 -> compute unembed ONLY for token index `logits_last_only_idx` (prefill speed!)
    std::vector<int> logits_rows;       // non-empty (and logits_last_only_idx < 0) -> logits of exactly these batch rows (<= 64), compact in this order
    bool record_verify_ring = false;    // save per-token ShortConv states [0..7] for O(1) zero-replay rollback!
    bool want_topk = false;             // fused unembed+topk: produce exact top-128 candidate rows instead of full logits
    bool is_tree = false;               // exact Multi-Branch Tree verify (M <= 32, non-destructive KV & ShortConv!)
    int tree_anchor_pos = 0;            // anchor_pos for tree root node 0
    std::vector<int32_t> tree_parent;   // [M], parent[0] = -1, parent[m] < m
    std::vector<uint32_t> tree_anc_mask;// [M], bit j set iff tree node j is an ancestor of m (inclusive)
};

struct InkDraftTree {
    int M = 0;
    bool is_linear = false;
    float expected_gain = 1.0f;  // expected_tps / plain_tps
    std::vector<int32_t> tok_ids;
    std::vector<int32_t> parents;
    std::vector<int32_t> depths;
    std::vector<uint32_t> anc_masks;
};

struct DspPoolNodeHost {
    int32_t tok;
    int32_t parent_pool;
    int32_t depth;
    float logp;
};

struct InkMetalRunner {
    mtl::Context* cx = nullptr;
    InkMetalModel* mod = nullptr;
    InkMetalVision vis;

    int lib_codecs = -1, lib_ops = -1, lib_dspark = -1, lib_vis = -1, lib_mpp = -1;
    bool is_apple10 = false;
    int kv_fp8 = 0;   // 0 = main KV cache FP16 (default), 1 = FP8_E4M3 (half capacity/bandwidth)
    bool trace_experts = std::getenv("INK_TRACE_EXPERTS") != nullptr;
    std::vector<std::pair<std::string, size_t>> prof_marks;   // INK_TIMELINE: (label, dispatch index)

    // INK_TIMELINE=<file> GPU sync-bubble instrumentation: the wrappers below time every
    // synchronous GPU submission round trip (encode+commit+wait wall, plus the command
    // buffer's GPU execution window) into the innermost open timeline frame. When the
    // timeline is off the calls forward verbatim — one predictable branch, no clocks.
    double tl_run_graph(const std::vector<mtl::Dispatch>& ds, size_t count = (size_t)-1) {
        if (!ink2::tl::on()) return cx->run_graph(ds, count);
        const double t0 = ink2::tl::now_s();
        const double g = cx->run_graph(ds, count);
        ink2::tl::note_gpu(g, ink2::tl::now_s() - t0);
        return g;
    }
    double tl_run_graph_range(const std::vector<mtl::Dispatch>& ds, size_t begin, size_t end) {
        if (!ink2::tl::on()) return cx->run_graph_range(ds, begin, end);
        const double t0 = ink2::tl::now_s();
        const double g = cx->run_graph_range(ds, begin, end);
        ink2::tl::note_gpu(g, ink2::tl::now_s() - t0);
        return g;
    }
    double tl_run_graph_seg(const std::vector<mtl::Dispatch>& ds, const std::vector<int>& cuts,
                            void (*at_cut)(void*, int), void* user) {
        if (!ink2::tl::on()) return cx->run_graph_seg(ds, cuts, at_cut, user);
        const double t0 = ink2::tl::now_s();
        const double g = cx->run_graph_seg(ds, cuts, at_cut, user);
        ink2::tl::note_gpu(g, ink2::tl::now_s() - t0);
        return g;
    }

    bool use_mpp = false, use_mpp_trunk_f16 = false, use_dspark_f16 = false;
    int mpp_decomp_cap = 0;

    // Metal 4 MPP Neural Accelerator pipelines (active when lib_mpp >= 0)
    mtl::Pipeline p_mpp_f32_to_f16, p_mpp_bf16_to_f16, p_mpp_q8_to_f16, p_mpp_sk_to_f16;
    mtl::Pipeline p_mpp_sf4_to_f16;
    mtl::Pipeline p_mpp_mm_16_64, p_mpp_mm_32_64, p_mpp_mm_64_64, p_mpp_mm_64_128, p_mpp_mm_128_64;
    mtl::Pipeline p_mpp_split_qrsg, p_mpp_split_kv, p_mpp_ctrl_fuse_gf;
    mtl::Pipeline p_mpp_moe_plan, p_mpp_moe_gather;
    // [codec: 0=sf4, 1=mx8, 2=gen][bucket: 0=16, 1=32, 2=64, 3=128]
    mtl::Pipeline p_mpp_moe_gu_dir[3][4], p_mpp_moe_dn_dir[3][4];
    mtl::Pipeline p_mpp_moe_combine, p_mpp_prep_qr, p_mpp_relpos_gqa_pf;

    // Pipelines
    mtl::Pipeline p_lin_bf16_mv1, p_lin_bf16_mv, p_lin_bf16_mm8, p_lin_bf16_mm;
    mtl::Pipeline p_lin_q8_mv1, p_lin_q8_mv, p_lin_q8_mm8, p_lin_q8_mm;
    mtl::Pipeline p_lin_i4_mv1, p_lin_i4_mv;
    mtl::Pipeline p_lin_i4_mv1_xq8;   // experimental int8-activation variant (env INK_I4XQ8=1)
    mtl::Pipeline p_mpp_i4_to_f16;
    mtl::Pipeline p_attnproj_fused;
    mtl::Pipeline p_attnproj_fused_mv;
    mtl::Pipeline p_attnproj_fused_xq8p;
    mtl::Pipeline p_attnproj_fused_mv_xq8p;
    mtl::Pipeline p_xquant_rows;
    mtl::Pipeline p_attnproj_fused_norm_mv1;
    mtl::Pipeline p_attnproj_fused_norm_mv;
    mtl::Pipeline p_lin_q8_mv1_wide;
    mtl::Pipeline p_lin_f32, p_lin_f32_mm, p_lin_f32_exact_mm;
    mtl::Pipeline p_lin_bf16w, p_lin_bf16w_mm, p_lin_bf16w_exact_mm;
    mtl::Pipeline p_lin_sk[9], p_lin_sk5_mm8, p_lin_sk6_mm8, p_unemb_topk_sk6_mm8, p_unemb_topk_merge;
    mtl::Pipeline p_lin_sf4_mv1, p_lin_sf4_mv;
    mtl::Pipeline p_lin_sf4_tglut_mv1, p_lin_sf4_tglut_mv;
    mtl::Pipeline p_unemb_argmax_q8, p_unemb_argmax_bf16, p_unemb_argmax_sk6, p_argmax_part;
    mtl::Pipeline p_topk_pass1, p_topk_merge;
    mtl::Buffer bd_tk_p1, bd_tk_p2, bd_tk_out, bd_tk_fin;   // top-128 candidate scratch (#6779 metal port)
    mtl::Buffer bd_tk_part;                                // fused unembed+topk per-tile partial keys [16 rows][3136 tiles][128]
    mtl::Buffer bd_fk_a, bd_fk_b, bd_fk_out;                 // merge ping-pong + final rows
    int fused_topk_ready = 0;
    int topk_rows_cap = 0;
    mtl::Pipeline p_unemb_argmax_m_q8, p_unemb_argmax_m_bf16, p_unemb_argmax_m_sk6, p_argmax_part_m;
    mtl::Pipeline p_moe_plan, p_moe_gu, p_moe_dn, p_moe_gu_sk23, p_moe_gu_sk23_stg, p_moe_gu_sk23_lr, p_moe_gu_sk23_mm, p_moe_gu_sk23_mm_xstg, p_moe_dn_sk23, p_moe_dn_sk23_mm, p_moe_red8;
    mtl::Pipeline p_moe_gu_sk23_mma, p_moe_dn_sk23_mma;
    mtl::Pipeline p_moe_gu_sk23_sparse, p_moe_gu_sk23_sparse_red;
    mtl::Pipeline p_moe_gu_sf4, p_moe_dn_sf4, p_moe_gu_mx8, p_moe_dn_mx8;
    mtl::Pipeline p_moe_gu_sk2, p_moe_dn_sk2, p_moe_gu_sk3, p_moe_dn_sk3, p_moe_gu_sk4, p_moe_dn_sk4, p_moe_gu_sk5, p_moe_dn_sk5;
    mtl::Pipeline p_moe_gu_mm_sf4, p_moe_dn_mm_sf4, p_moe_gu_mm_mx8, p_moe_dn_mm_mx8, p_moe_gu_mm_gen, p_moe_dn_mm_gen;
    mtl::Pipeline p_moe_fused;
    int layer_homog_gu[24]{};
    int layer_homog_dn[24]{};
    uint32_t layer_gu_mask[24]{};
    uint32_t layer_dn_mask[24]{};

    mtl::Pipeline p_emb_bf16, p_emb_q8;
    mtl::Pipeline p_attn_res_mix, p_attn_res_mix_norm, p_ctrl_cat, p_ctrl_apply, p_ctrl_gf_64, p_ctrl_fuse_norm, p_rms_norm, p_add; mtl::Pipeline p_axpby_lcd;
    mtl::Pipeline p_ctrl_gf_64_bf16;
    mtl::Pipeline p_sconv4_multi, p_sconv4_attn_res, p_moe_red8_sconv_add, p_sconv4_pf, p_sconv4_pf_commit;
    mtl::Pipeline p_sconv4_tree, p_sconv4_attn_res_tree, p_sconv4_mlp_add_tree, p_sconv4_tree_commit;
    mtl::Pipeline p_qr_clip_tau, p_kv_store_f16, p_kv_store_tree_f16, p_kv_tree_commit_f16;
    mtl::Pipeline p_qkvr_fused, p_qkvr_fused_tree;   // INK_QKVR_FUSE=1: Target-A per-visit mega-fusion
    mtl::Pipeline p_relpos_gqa, p_relpos_gqa_splitk, p_relpos_gqa_splitk_red, p_relpos_tree_gqa_splitk;
    mtl::Pipeline p_attn_tap_ref;  // INK_ATTN_TAP: debug-only attention-probability tap
    mtl::Pipeline p_zsloom_write, p_zsloom_inject;  // INK_ZSLOOM loom-zeroshot probe
    mtl::Pipeline p_router_topk8, p_router_topk8_plan_m1, p_softcap, p_argmax_rows, p_argmax_prob;
    // LoopBridge KV fold (Cut-1): in-loop global remap (L11/L17) + post-loop coda remap (L23).
    mtl::Pipeline p_kfold_loop, p_kfold_post;
    // LoopBridge Cut-2: decode LoRA/router/gate deltas.
    mtl::Pipeline p_lb_gemv_a, p_lb_gate_delta, p_lb_pre_a, p_lb_pre_b;

    mtl::Pipeline p_dsp_mix, p_dsp_ctx_kv, p_dsp_ctx_kv_tree, p_dsp_ctx_kv_tree_commit, p_dsp_init_bf16, p_dsp_init_q8;
    // INK_DSPARK_ROPE_PLUS1=1 (research/dspark-rope-alignment-design.md): shift the draft-block
    // q/k rope base position by +1, matching the vendor fill-in/anchor-first convention
    // ([apos+1..apos+8] output-side numbering vs our [apos..apos+7] input-side). Official mtp
    // weights are only valid in the vendor convention; distilled weights in ours. Default OFF:
    // bias 0 keeps every path bitwise-identical to pre-switch behavior (merge gate: mock 82/82).
    // Host-side bias is exactly equivalent to a kernel change — dspark_qk_norm_rope only reads
    // one scalar apos. Attention dispatches keep the raw anchor_pos: theirs is window-index
    // semantics, not rope. CPU/CUDA get the same switch for cross-backend consistency.
    static inline int dsp_rope_bias() {
        static const int b = std::getenv("INK_DSPARK_ROPE_PLUS1") ? 1 : 0;
        return b;
    }
    mtl::Pipeline p_dsp_qk_rope, p_dsp_attn, p_dsp_swiglu;
    mtl::Pipeline p_dsp_mjoint_bf16, p_dsp_mjoint_q8, p_dsp_mjoint_tree_bf16, p_dsp_mjoint_tree_q8, p_dsp_mrnn, p_dsp_mrnn_tree, p_dsp_add_bias;
    mtl::Pipeline p_dsp_comb_s1, p_dsp_comb_s2;
    mtl::Pipeline p_dsp_add_bias7, p_dsp_top512, p_dsp_score512_bf16, p_dsp_score512_q8, p_dsp_score512_sk6, p_dsp_score512_red;
    mtl::Pipeline p_dsp_build_meff_q8, p_dsp_meff_argmax_q8, p_dsp_meff_top3_q8, p_dsp_top3_red;
    mtl::Pipeline p_dsp_meff_gumbelscan_q8;   // INK_DSPARK_SAMPLED=1 dense-row + Gumbel chain scan
    mtl::Pipeline p_dsp_qsum_red, p_dsp_qnorm_apply;  // sampled-chain softmax stats reduce + q materialize
    // D-cut (INK_SPEC_DCUT=1, spec dcut-port-spec.md): Top-2 chain argmax + margin reduce.
    mtl::Pipeline p_dsp_meff_argmax2_q8, p_dsp_margin2_red;
    mtl::Pipeline p_dsp_meff_top4_q8, p_dsp_beam4_init_s1, p_dsp_mjoint_beam4_bf16, p_dsp_mjoint_beam4_q8;
    mtl::Pipeline p_dsp_mrnn_beam4, p_dsp_meff_beam4_top2_q8, p_dsp_beam4_select;
    mtl::Pipeline p_vsl_remap;
    // Outcome-probe instrumentation (INK_DRAFT_TOP8_DUMP): fused top-2-compatible
    // chain scan + top-8 partials + softmax normalization, see ink_metal_dspark.metal §12c.
    mtl::Pipeline p_dsp_meff_top8scan_q8, p_dsp_top8_reduce;

    // vocab-shortlist in-graph remap: ids[0..count-1] crop-row -> original token id, inserted right
    // after the argmax/top-k reduction that produced them so every downstream consumer (embed gather,
    // markov row lookup, verify input) sees original ids. No dispatches in non-shortlist mode.
    void push_vsl_remap(std::vector<mtl::Dispatch>& ds, const mtl::Arg& ids_arg, int count) {
        if (!vsl.active || count <= 0) return;
        mtl::Dispatch d;
        d.p = &p_vsl_remap;
        d.grid[0] = 1; d.tg[0] = (uint32_t)count;
        d.args = {ids_arg, mtl::Arg::B(bd_vsl_ids), mtl::Arg::V(vsl.n())};
        ds.push_back(std::move(d));
    }
    bool use_dspark_meff = false;
    // D-cut (dcut-port-spec.md §2 scheme A): INK_SPEC_DCUT=1 switches the chain argmax to the
    // Top-2 variant so every chain step also emits its top1-top2 margin. Off = the classic
    // Top-1 kernel pair runs, bitwise identical to pre-D-cut.
    bool use_dcut_margins = [] {
        const char* e = std::getenv("INK_SPEC_DCUT");
        return e && e[0] != '0';
    }();
    float last_draft_margins[8] = {};
    double last_draft_gpu_ms = 0.0;

    // ---- INK_DRAFT_TOP8_DUMP=<file> (outcome-probe-instrumentation-spec.md) ----
    // Per draft chain step, dump the drafter chain head's exact top-8 candidate ids +
    // softmax probabilities q_i(v) as JSONL rows joinable to INK_VERROW_DUMP rows on
    // (slot, pos, i) + plen (the plen key guards the fg-probe P1-1 cross-request slot
    // reuse false-match). Pure sidecar: when unset, zero added dispatches, zero host
    // work, bitwise-identical chain. When set, the chain scan runs the top8scan kernel
    // whose stride-2 partial writes are bit-identical to dspark_meff_argmax2_q8, so the
    // chain tokens/margins are unchanged; the top-8/softmax outputs are additional
    // side writes. Requires use_dspark_meff (the classic non-meff path is warned once
    // and skipped). probs are softmax over cap*tanh(z/cap) transformed logits — the
    // same softcap the verifier applies — normalized over the full cropped vocab.
    bool use_draft_top8 = [] {
        const char* e = std::getenv("INK_DRAFT_TOP8_DUMP");
        return e && e[0];
    }();
    // ---- INK_DRAFT_LATENT_DUMP=<file> (ecospec-phase1-implementation-spec.md change 2) ----
    // Chain-path draft-time feature channel: after each mrnn dispatch in
    // dspark_draft_block8, a p_copy_f32 sidecar persists the step latent (256 fp32)
    // into bd_latent_steps[(s-1)*256] (~1us/step, never read back into the numeric
    // path). After the graph the host appends one binary record per step
    // (16B key header + 256 fp32) with join keys mirroring INK_DRAFT_TOP8_DUMP:
    // slot/apos/i/plen, pos = apos + i, dump row i = chain step s = i+1. Pure
    // sidecar: env unset -> no buffer allocated, zero added dispatches, bitwise
    // identical. Tree-path main-stem latents persist in bd_tree_states already;
    // their host read is a separate follow-up (chain capture is the batch-1
    // production protocol). Distribution-shift defense: this is strictly the
    // draft-time latent — no verify-time hidden may ever join the feature side.
    bool use_draft_latent = [] {
        const char* e = std::getenv("INK_DRAFT_LATENT_DUMP");
        return e && e[0];
    }();
    mtl::Buffer bd_latent_steps;   // [8][256] fp32, lazily allocated when env set

    // Shared INK_DRAFT_LATENT_DUMP write-out for both draft paths (chain block8 and
    // tree main stem). hdr[7] carries the path tag: 0 = chain step latent from
    // bd_latent_steps, 1 = tree main-stem step latent from bd_tree_states. Keys and
    // step semantics are identical across paths (i = draft index 0..n-1, pos = apos+i,
    // latent of chain step s = i+1 predicting chain[i+1]).
    void latent_dump_records(int slot, int anchor_pos, int n, const float* lat_base,
                             const int32_t* chain, int path_tag) {
        if (!use_draft_latent || n <= 0) return;
        static FILE* latfp = [] {
            const char* p = std::getenv("INK_DRAFT_LATENT_DUMP");
            if (!p || !p[0]) return (FILE*)nullptr;
            FILE* f = std::fopen(p, "ab");
            if (!f) {
                std::fprintf(stderr, "[ink LATENT] open failed: %s\n", p);
            } else {
                std::fprintf(stderr, "[ink LATENT] draft latent capture -> %s "
                                     "(binary DLD1: 8xi32 keys + 256 f32; join slot/apos/i/plen; hdr[7] path 0=chain 1=tree-main)\n", p);
            }
            return f;
        }();
        static bool lat_meta_done = false;
        if (latfp && !lat_meta_done) {
            lat_meta_done = true;
            std::string mp = std::string(std::getenv("INK_DRAFT_LATENT_DUMP")) + ".meta.json";
            FILE* mf = std::fopen(mp.c_str(), "w");
            if (mf) {
                std::fprintf(mf, "{\"format\":1,\"magic\":\"DLD1\",\"dtype\":\"float32\",\"latent_dim\":256,\"record_bytes\":1056,\"hdr\":\"8xi32: magic,version,slot,apos,i,plen,draft_tok,path(0=chain,1=tree-main)\",\"join_keys\":[\"slot\",\"apos\",\"i\",\"plen\"],\"pos\":\"apos+i\",\"semantics\":\"mrnn latent of chain step s=i+1, the drafter state predicting chain[i+1] before the step-s scan; strictly draft-time, no verify hidden\"}\n");
                std::fclose(mf);
            }
        }
        if (!latfp) return;
        const int plen = (slot >= 0 && slot < 64) ? draft_slot_plen[slot] : -1;
        for (int i = 0; i < n; ++i) {
            int32_t hdr[8] = {};
            hdr[0] = 0x444C4431;   // 'DLD1'
            hdr[1] = 1;
            hdr[2] = slot;
            hdr[3] = anchor_pos;
            hdr[4] = i;
            hdr[5] = plen;
            hdr[6] = chain[i + 1];
            hdr[7] = path_tag;
            std::fwrite(hdr, 4, 8, latfp);
            std::fwrite(lat_base + (size_t)i * 256, sizeof(float), 256, latfp);
        }
        std::fflush(latfp);
    }
    // plen of the request currently occupying each backend slot, fed by the serve
    // layer through dspark_note_plen() before each draft (-1 = unknown/noted nowhere).
    int draft_slot_plen[64] = {};

    // ---- INK_DSPARK_SAMPLED=1 (nongreedy-spec-decoding-spec.md, full Leviathan chain) ----
    // When set AND the serve layer notes the request as non-greedy + penalty-free
    // (dspark_note_sampling), dspark_draft_block8 draws each chain step from the drafter
    // distribution q = softmax(alpha·z) via exact Gumbel-argmax sampling on device
    // (dspark_meff_gumbelscan_q8) instead of the argmax. alpha = beta / T_draft folds the
    // CE-rate sharpness power transform into the draft temperature: INK_DSPARK_DRAFT_TEMP
    // (default: the request temperature noted by the serve layer), INK_DSPARK_DRAFT_BETA
    // (default 1.0). The dense corrected z rows are materialized into bd_qrows as a scan
    // side output, read back over UMA after the graph (~800KB x 7 rows, microseconds
    // against the verify pass's GB-scale stream) and normalized in fp64 on the host into
    // sampled_qrows — the exact distribution the Gumbel rule implements. Greedy or
    // penalties requests keep the argmax chain verbatim (one-hot q), and with the env
    // unset the entire path is cold: no dispatches change, bitwise identical.
    // Requires use_dspark_meff (the dense corrected row only exists in the M_eff factored
    // scan); the classic hidden_out path falls back to argmax with a one-time warning.
    bool use_dspark_sampled = [] {
        const char* e = std::getenv("INK_DSPARK_SAMPLED");
        return e && e[0] == '1';
    }();
    float draft_note_temp[64] = {};       // request temperature noted per slot (0 = greedy)
    bool draft_note_sample[64] = {};      // non-greedy && penalty-free note per slot
    std::mt19937_64 draft_rng;            // independent stream, seeded on first sampled draft
    bool draft_rng_seeded = false;
    mtl::Buffer bd_qrows;                 // [7, vn] dense rows: z after scan, normalized q after qnorm_apply
    mtl::Buffer bd_qn_part, bd_qn_stat;   // scan softmax partials [nparts*2] + per-step stats [7*2]
    std::vector<float> sampled_qrows;     // host-normalized q rows [7 * vn], valid after a sampled draft
    int sampled_qrows_n = 0;              // rows valid in sampled_qrows (0 = last draft was argmax)

    // Limits & capacities
int max_slots = 1;
int max_ctx = 8192;
int pass_override = 0;            // 0 = model config; 1..num_passes forces loop count (LoopSpec/LoopCD experiments)
    // INK_GATEB deep-prefix probe: when set, core-pass-0 attention reads the FINAL-pass
    // KV storage instead of pass-0 (Floodgates Figure-4 r=R arm). Writes still go to
    // pass-0 storage, so deep cache written by an earlier full-depth pass is not corrupted.
    int gateb_deep = 0;
    // INK_CODA_MIRROR=1/2 (design/coda-mirror-kv-prereg.md): coda visits for phys layers
    // 18..22 (visits core_start + alloc_passes*core_len + 0..4) read the mirrored prelude
    // visit's KV (phys 5-i, i = ip-18) instead of their own, and skip their own KV store.
    // Phys 23 (the only full-attn coda layer) is NOT mirrored — SWA/full window mismatch.
    // Mode 1 = mirrored pairing (18+i <- 5-i), mode 2 = deepest-uniform (all <- phys 5).
    // KV memory is unchanged in this probe (buffers still allocated); savings are a
    // structural corollary measured, not implemented here. Tree-verify commits into
    // mirrored coda buffers are harmless garbage in rows the coda never reads.
    int coda_mirror = 0;   // 0=off (default), 1=mirrored, 2=uniform
    // mirror source visit for a coda visit, or -1 if not mirrored. Requires the
    // prelude/coda symmetry n_phys-core_end == core_start (6==6 for Inkling-2-Mini).
    int coda_mirror_src(int visit) const {
        if (!coda_mirror) return -1;
        const auto& c = mod->man.c;
        const int clen = c.core_end - c.core_start;
        const int coda0 = c.core_start + c.alloc_passes * clen;
        if (visit < coda0 || visit >= c.n_visits) return -1;
        const int ip = c.phys_for_visit(visit);
        const int i = ip - c.core_end;              // coda layer index 0..5
        if (i < 0 || i >= c.core_start - 1) return -1;   // only phys 18..22 (i 0..4); phys 23 (i=5) excluded
        const int src_phys = (coda_mirror == 2) ? (c.core_start - 1) : (c.core_start - 1 - i);
        return src_phys;  // prelude visits are pass-0 visits 0..core_start-1, indexed by phys directly
    }

float early_exit_tau = 0.0f;      // INK_EE env or set directly: if >0, decode M=1 can exit the loop core early
long ee_fired = 0, ee_total = 0, ee_passes_run = 0;   // early-exit counters (run/pass granularity)
    int max_batch = 512;  // max tokens per forward_batch chunk
    int swa_ring = 1024;  // SWA KV ring stride (>= swa_win + max_batch, 64-aligned, capped at max_ctx)
    int swa_span_cap = 0; // max safe per-slot token span once pos >= swa_ring (0 = no cap)
    bool use_dspark = true;

    // KV Cache & ShortConv State Pools (allocated for max_slots)
    // 40 SWA visits -> ring [max_slots, 1024, 8, 128] FP16 per SWA visit
    // 8 Global visits -> linear [max_slots, max_ctx, 8, 128] FP16 per Global visit
    std::vector<mtl::Buffer> kv_k;        // [48]
    std::vector<mtl::Buffer> kv_v;        // [48]
    std::vector<int> visit_kv_stride;     // [48]: 1024 for SWA, max_ctx for global

    // ShortConv 3-lag history pools per visit: [48]
    std::vector<mtl::Buffer> sc_hist_k;    // [max_slots, 3, 1024]
    std::vector<mtl::Buffer> sc_hist_v;    // [max_slots, 3, 1024]
    std::vector<mtl::Buffer> sc_hist_attn; // [max_slots, 3, 2304]
    std::vector<mtl::Buffer> sc_hist_mlp;  // [max_slots, 3, 2304]

    // Per-step ShortConv verify ring [48] x [32, C] (serves BOTH linear 8x3 verify ring AND Tree M<=32 raw save!)
    std::vector<mtl::Buffer> sc_ring_k;
    std::vector<mtl::Buffer> sc_ring_v;
    std::vector<mtl::Buffer> sc_ring_attn;
    std::vector<mtl::Buffer> sc_ring_mlp;

    // Tree verify scratch KV [48] x [32, 8, 128] FP16 (6 MiB total) + DSpark tree ctx KV [3] (384 KiB)
    std::vector<mtl::Buffer> tree_k;
    std::vector<mtl::Buffer> tree_v;
    mtl::Buffer dsp_tree_k[3], dsp_tree_v[3];
    mtl::Buffer b_tree_parent, b_tree_anc_mask, b_tree_path;
    mtl::Buffer bd_tree_states, bd_tree_top3_i, bd_tree_top3_v, bd_tree_btoks;
    mtl::Buffer bd_beam_st_in, bd_beam_st_out, bd_beam_lat, bd_beam_joint, bd_beam_rproj;
    mtl::Buffer bd_beam_toks, bd_beam_logp, bd_beam_pidx, bd_beam_pool;

    // DSpark context KV caches (3 layers: layers 0 & 2 are compact SWA-1025 rings, layer 1 is global!)
    mtl::Buffer dsp_ctx_k[3], dsp_ctx_v[3];
    int dsp_kv_stride[3] = {1025, 8192, 1025};
    mtl::Buffer dsp_frnn_slot;   // [max_slots, 2304] latest committed f_rnn (for pos = apos - 1)
    mtl::Buffer dsp_frnn_tmp;    // [max_batch, 2304]
    std::string pending_vision_path;  // Lazy on-demand Vision loading (saves ~900 MiB wired RAM on 16/32 GB Macs!)

    // Workspace buffers for forward_batch (sized to max_batch)
    mtl::Buffer b_slot_ids, b_pos, b_tok_ids, b_is_img, b_img_emb;
    mtl::Buffer b_active_slots, b_slot_tok_off, b_slot_tok_cnt, b_slot_tok_idx;
    mtl::Buffer b_cur, b_res, b_blocks;    // b_blocks: [6, max_batch, 2304]
    // INK_ZSLOOM loom-zeroshot probe (env-gated, zero cost when off):
    // per-slot entity registry reg[slot][pass][ll][head][128] fp32 + per-row write mask.
    ink2::zsl::Cfg zsl_cfg;
    mtl::Buffer b_zsl_reg, b_zsl_wmask;
    mtl::Buffer b_prelude;                 // [max_batch, 2304]
    mtl::Buffer b_bank_blk, b_bank_out;    // cross-pass bank: 1 block + layer 17 output
    mtl::Buffer b_lcd_h1;                  // LoopCD-Hidden: pass-0 hidden snapshot [max_batch, 2304]
    mtl::Buffer b_msgs;                    // [4, max_batch, 2304]
    mtl::Buffer b_in3;                     // [3, max_batch, 2304] (Q/K/V inputs)
    mtl::Buffer b_cat, b_ctrl_gate;        // [max_batch, 4608], [max_batch, 64]
    // ctrlgate pass-bias (opt-in): folded [4 kinds][12 loop layers][2 pass slots]
    // [2 gates(forget,message)][2304] fp32 sidecar. cx->alloc is zeroed, so the
    // default path binds zeros AND has_ctrlgate_bias==0 keeps the bias add out of
    // the controller kernels entirely (bit-identical by construction).
    mtl::Buffer b_ctrlgate_bias;
    int has_ctrlgate_bias = 0;
    // byte offset of the [forget,message] pair for one firing in b_ctrlgate_bias
    size_t ctrlgate_pair_bytes(int kind, int ll, int pass_slot) const {
        return ((size_t)((kind * 12 + ll) * 2 + pass_slot) * 2) * 2304 * 4;
    }
    // LoopBridge (opt-in, INK_LOOPBRIDGE=<adapter.safetensors>): cross-pass KV fold maps,
    // loaded fp32 and transposed at load time to [k][off][p][h][i][o] (loop) / [h][i][o]
    // (post) so the fold kernels stream contiguous weight columns. Allocated only when the
    // adapter loads; with INK_LOOPBRIDGE unset there are zero extra dispatches and zero
    // extra state traffic (same bit-identity pattern as ctrlgate).
    mtl::Buffer b_lb_kloop, b_lb_vloop, b_lb_kpost, b_lb_vpost;
    int has_loopbridge = 0;
    bool pkv_memcpy_active = false;
    int pkv_src_pass = 0;   // INK_PREFILL_PASSES - 1, resolved at init when active
    std::string lb_adapter_path;
    // per-slot fold lifecycle: seen_prefill = the slot has contributed >1 token in a
    // non-tree step (i.e. a real prompt prefill happened); folded = the one-shot
    // prefill->decode KV fold already ran. Both reset in reset_slot().
    std::vector<uint8_t> lb_seen_prefill, lb_folded;
    // INK_PREFILL_KV_MODE=memcpy arm (yoco-prefill P1): per-slot replication state.
    // When INK_PREFILL_PASSES reduces the pure-prefill pass count, the skipped passes'
    // KV/ShortConv slots keep stale content. The memcpy arm copies the last executed
    // prefill pass's rows into the skipped pass slots once per slot, at the first
    // decode-phase step the slot contributes to (same boundary as the LoopBridge fold).
    std::vector<uint8_t> pkv_seen_prefill, pkv_replicated;
    // ---- LoopBridge Cut-2 decode-weight deltas (same INK_LOOPBRIDGE sidecar) ----
    // Per-layer contiguous fp32 blobs (18 layers = physical 6..23):
    //   b_lb_wpre_a: per layer [528, 2304]  = [qa;ka;va;ga;ra] rows (pre-attention stage A)
    //   b_lb_wpre_b: per layer [8576, 128]  = [qb;kb;vb;gb;rb] rows padded to 16 active
    //   b_lb_wolin_a/b: per layer o.linear pair (a [128,3072], b [2304,128])
    //   b_lb_router: per layer [128, 2304] router delta weight
    //   b_lb_gate_a/b: per loop layer (12) message-gate down_proj pairs [4][16,4608]/[4][64,16]
    mtl::Buffer b_lb_wpre_a, b_lb_wpre_b, b_lb_wolin_a, b_lb_wolin_b, b_lb_router, b_lb_gate_a, b_lb_gate_b;
    // Merged Block-AttnRes query tables (base + delta, fp32 exactness per ToggleQueryDelta):
    //   b_lb_attnq: per layer ip in 6..23 rows match base attn_queries.(ip-1)
    //   b_lb_mlpq:  per layer ip in 6..23 rows match base mlp_queries.ip (always 1 row)
    //   b_lb_outq / b_lb_msgq: output_query / message queries [12,4,2304]
    mtl::Buffer b_lb_attnq, b_lb_mlpq, b_lb_outq, b_lb_msgq;
    // per-layer merged attention-query row counts / float offsets into b_lb_attnq (1 for SWA,
    // 3 for global layers), indexed by physical layer 6..23
    std::vector<int> lb_attnq_rows, lb_attnq_off;
    // scratch z for the two-stage LoRA: [max_batch, 768] fp32 (rows 0..527 used by pre,
    // 640..767 free; o.linear reuses rows 0..127 in a later dispatch)
    mtl::Buffer b_lb_z;
    static constexpr size_t kLbWpreAFloats  = (size_t)528 * 2304;
    static constexpr size_t kLbWpreBFloats  = (size_t)8576 * 128;
    static constexpr size_t kLbWolinAFloats = (size_t)128 * 3072;
    static constexpr size_t kLbWolinBFloats = (size_t)2304 * 128;
    static constexpr size_t kLbRouterFloats = (size_t)128 * 2304;
    static constexpr size_t kLbGateAFloats  = (size_t)4 * 16 * 4608;
    static constexpr size_t kLbGateBFloats  = (size_t)4 * 64 * 16;
    mtl::Buffer b_q, b_k_raw, b_v_raw, b_k, b_v, b_r, b_kd_taps, b_vd_taps;
    mtl::Buffer b_sinks, b_gate_attn, b_attn_out, b_attn_part_o, b_attn_part_ml, b_wo_raw, b_wo;
    mtl::Buffer b_attn_tap, b_attn_tap_sink;   // INK_ATTN_TAP: [8 slots, 8 rows, 24 heads, swa_ring] fp32 probs
    static constexpr int kTapMaxSlots = 8;     // max simultaneously tapped visits
    static constexpr int kTapRowCap = 8;       // tap gated to M <= 8
    bool attn_tap_enabled = std::getenv("INK_ATTN_TAP") != nullptr;  // capture gate; dir from INK_ATTN_TAP
    mtl::Buffer b_mlp_in, b_r_logits, b_topk_idx, b_topk_w;
    mtl::Buffer b_topk_trace;            // [48, MB, top_k] per-visit expert ids when INK_TRACE_EXPERTS is set
    mtl::Buffer b_moe_uexp, b_moe_uoff, b_moe_ucnt, b_moe_pairs, b_moe_meta, b_moe_tiles;
    mtl::Buffer b_moe_h, b_moe_hpart, b_moe_yp, b_moe_raw, b_moe_out;
    mtl::Buffer b_moe_done;             // fused gu+dn worker counters (128 per-expert + ticket)
    mtl::Buffer b_h_out, b_h_norm, b_h_gather, b_logits, b_argmax, b_argmax_p, b_ee_norm;
    mtl::Buffer b_taps4;                   // [4, max_batch, 2304] for DSpark taps [5, 23, 41, 48]
    mtl::Buffer b_htap;                    // [8, max_batch, 2304] INK_HTAP: hidden-state taps at configurable visits
    mtl::Buffer b_qkvtap;                  // [n_visits, qd+2*kvd] INK_QKV_TAP: raw projection outputs (pre-sconv/pre-clip), M==1 decode only
    mtl::Buffer b_actcap;                  // [n_visits, 3, 2304] INK_ACTCAP: final normalized attention-projection INPUTS (GPTQ calibration capture), M==1 decode only
    mtl::Buffer b_xq, b_xqs;               // x-quant cache: int8 rows + fp32 scales, dense [3*MB, 2304] (design/xquant-cache-architecture.md)

    // DSpark Block-8 scratch buffers (M=8)
    mtl::Buffer bd_cur, bd_res, bd_h, bd_q, bd_k, bd_v, bd_ao, bd_proj;
    mtl::Buffer bd_mg, bd_mu, bd_mh, bd_logits, bd_comb;
    mtl::Buffer bd_state, bd_joint, bd_rproj, bd_latent, bd_corr;
    mtl::Buffer bd_tok_chain, bd_part_val, bd_part_idx, bd_cand_val, bd_cand_idx;
    mtl::Buffer bd_dcut_margin;   // [8] floats, per-step top1-top2 margins (dcut only)
    mtl::Buffer bd_meff_sc, bd_meff_q;
    // INK_DRAFT_TOP8_DUMP scratch: per-chain-step top-8 ids/values + softmax normalization.
    // Layout: first the final per-step slices ([8 steps][8 entries]; t8sum per-step [Z, gmax]),
    // then the scan-partial scratch areas at fixed offsets (nparts up to 16384 entries per
    // partial, matching the bd_part_val/idx allocation ceiling).
    mtl::Buffer bd_top8_v, bd_top8_i, bd_t8sum;

    // Metal 4 MPP workspace & optional concatenated FP16 trunk cache (on >= 24 GiB working-set Macs)
    mtl::Buffer b_mpp_x_f16, b_mpp_tmp_out, b_mpp_qh, b_mpp_rh;
    mtl::Buffer b_mpp_srt_pair, b_mpp_pair_pos, b_mpp_tiles_128, b_mpp_tiles_64, b_mpp_tiles_32, b_mpp_tiles_16, b_mpp_meta;
    mtl::Buffer b_mpp_xs, b_mpp_hs, b_mpp_ye;
    mtl::Buffer w_qrsg_f16[24], w_k_f16[24], w_v_f16[24], w_wo_f16[24];
    mtl::Buffer w_ctrl_dn_f16[12][4], w_ctrl_gf_f16[12][4];
    mtl::Buffer w_dsp_q_f16[3], w_dsp_k_f16[3], w_dsp_v_f16[3], w_dsp_o_f16[3];
    mtl::Buffer w_dsp_g_f16[3], w_dsp_u_f16[3], w_dsp_d_f16[3];

    struct FeatureHistory {
        static constexpr int capacity = 2048;
        int sent = -1;
        std::vector<float> rows;
        std::vector<int> positions;
    };
    std::unordered_map<int, FeatureHistory> feature_history;
    double last_gpu_ms = 0.0;

    // ---- vocab shortlist (ink_vsl.h, docs/inkling-optimization/vocab-shortlist-design.md) ----
    // Active only with INK_VOCAB_SHORTLIST=1 + a manifest-embedded shortlist whose count matches
    // the unembed rows. vn is the OUTPUT vocab width everywhere below: logits rows, unembed GEMM N,
    // argmax/topk strides. Input-side widths (embed lookups) stay c.vocab_padded and are untouched.
    // bd_vsl_ids is the crop-row -> original-token-id table for the in-graph remap kernel.
    ink2::InkVsl vsl;
    int vn = 0;
    mtl::Buffer bd_vsl_ids;

    // kv_dtype_fp8: 1 allocates the main KV cache as FP8_E4M3 (half bytes/token, lossy);
    // tree scratch KV and the DSpark KV stay FP16 (tree rows requantize on commit).
    bool init(mtl::Context& ctx, InkMetalModel& m, int slots, int ctx_len, int batch_cap,
              bool enable_dspark, const std::string& vision_path,
              const std::string& kernel_dir, std::string& err, int kv_dtype_fp8 = 0,
              const std::string& ctrlgate_bias_path = "") {
        cx = &ctx;
        mod = &m;
        is_apple10 = cx->has_family_apple(10);
        kv_fp8 = kv_dtype_fp8 ? 1 : 0;
        max_slots = std::max(1, std::min(64, slots));
        max_ctx = std::max(256, ctx_len);
        max_batch = std::max(64, batch_cap);
        use_dspark = enable_dspark && m.man.c.has_dspark;

        // dspark/tap correctness guard (dspark-neon-audit.md 2026-12-04): the verify-path
        // tap capture assumes the full pass count — tap[i] is indexed by visit position in
        // the 48-execution unrolled loop. With INK_DECODE_PASSES/INK_PREFILL_PASSES reducing
        // the effective passes, the final-pass tap slots silently serve STALE hidden states
        // (captured at visit-start of a pass that now never runs) instead of erroring.
        // Draft proposals would then be driven by stale features: still "lossless" in the
        // spec-decode sense (verify decides), but acceptance collapses and the failure is
        // silent. Default 3-pass configs are unaffected; reduced-pass experiments
        // (LoopBridge interactions) must see this loudly.
        {
            const char* dp = std::getenv("INK_DECODE_PASSES");
            const char* pp = std::getenv("INK_PREFILL_PASSES");
            int reduced = 0;
            if (dp && std::atoi(dp) >= 1 && std::atoi(dp) < m.man.c.num_passes) reduced = std::atoi(dp);
            if (pp && std::atoi(pp) >= 1 && std::atoi(pp) < m.man.c.num_passes) reduced = std::max(reduced, std::atoi(pp));
            if (use_dspark && reduced) {
                std::fprintf(stderr,
                    "[ink dspark] WARNING: reduced passes (%d < %d) leave dspark tap slots STALE — "
                    "final-pass tap captures never refresh. Proposals are still lossless (verify decides) "
                    "but acceptance is meaningless in this configuration. Disable draft (--draft off) "
                    "for pass-reduction experiments, or implement pass-aware tap indexing first.\n",
                    reduced, m.man.c.num_passes);
            }
        }

        // INK_CODA_MIRROR=1/2 (design/coda-mirror-kv-prereg.md): see member comment.
        if (const char* cm = std::getenv("INK_CODA_MIRROR")) {
            coda_mirror = std::atoi(cm);
            if (coda_mirror < 0 || coda_mirror > 2) coda_mirror = 0;
            if (coda_mirror) {
                const auto& cc = m.man.c;
                const int clen = cc.core_end - cc.core_start;
                if (cc.n_phys - cc.core_end != cc.core_start) {
                    std::fprintf(stderr, "[ink coda-mirror] DISABLED: prelude/coda asymmetry (%d-%d vs %d) — probe is Inkling-2-Mini-specific\n",
                                 cc.n_phys, cc.core_end, cc.core_start);
                    coda_mirror = 0;
                } else {
                    std::fprintf(stderr, "[ink coda-mirror] mode=%d active: phys 18-22 read %s prelude KV, own KV store skipped (phys 23 excluded)\n",
                                 coda_mirror, coda_mirror == 2 ? "uniform deepest (phys 5)" : "mirrored (18+i <- 5-i)");
                }
                (void)clen;
            }
        }

        // vocab-shortlist resolution (ink_vsl.h): env-gated, hard error on every invalid combination.
        // The runner validates against the REAL unembed row count of this weight file.
        {
            ink2::InkManifest tmp;
            tmp.vocab_shortlist = m.man.vocab_shortlist;
            int64_t urows = 0;
            if (m.man.has("model.llm.unembed.weight")) urows = (int64_t)m.man.get("model.llm.unembed.weight").rows();
            if (!ink2::ink_vsl_resolve(tmp, urows, vsl, err)) return false;
            vn = vsl.active ? vsl.n() : m.man.c.vocab_unpadded;
            if (vsl.active) {
                fprintf(stderr, "[ink_metal] vocab shortlist active: %d/%d rows (unembed %.1f%% of full)\n",
                        vn, m.man.c.vocab_unpadded, 100.0 * vn / m.man.c.vocab_unpadded);
            }
        }

        // Compile Metal shader libraries
        if (!compile_shaders(kernel_dir, err)) return false;

        // Create pipelines
        p_lin_bf16_mv1 = cx->pipeline(lib_codecs, "ink_linear_bf16_mv1");
        p_lin_bf16_mv  = cx->pipeline(lib_codecs, "ink_linear_bf16_mv");
        p_lin_bf16_mm8 = cx->pipeline(lib_codecs, "ink_linear_bf16_mm8");
        p_lin_bf16_mm  = cx->pipeline(lib_codecs, "ink_linear_bf16_mm");
        p_lin_q8_mv1   = cx->pipeline(lib_codecs, "ink_linear_q8row_mv1");
        p_lin_i4_mv1   = cx->pipeline(lib_codecs, "ink_linear_i4g64s_mv1");
        p_lin_i4_mv1_xq8 = cx->pipeline(lib_codecs, "ink_linear_i4g64s_mv1_xq8");
        p_mpp_i4_to_f16 = cx->pipeline(lib_codecs, "ink_mpp_i4g64s_to_f16");
        p_lin_i4_mv    = cx->pipeline(lib_codecs, "ink_linear_i4g64s_mv");
        p_attnproj_fused = cx->pipeline(lib_codecs, "ink_attnproj_fused_mv1");
        p_attnproj_fused_mv = cx->pipeline(lib_codecs, "ink_attnproj_fused_mv");
        p_attnproj_fused_xq8p = cx->pipeline(lib_codecs, "ink_attnproj_fused_mv1_xq8p");
        p_attnproj_fused_mv_xq8p = cx->pipeline(lib_codecs, "ink_attnproj_fused_mv_xq8p");
        p_xquant_rows = cx->pipeline(lib_codecs, "ink_xquant_rows");
        p_attnproj_fused_norm_mv1 = cx->pipeline(lib_codecs, "ink_attnproj_fused_norm_mv1");
        p_attnproj_fused_norm_mv = cx->pipeline(lib_codecs, "ink_attnproj_fused_norm_mv");
        p_lin_q8_mv1_wide = cx->pipeline(lib_codecs, "ink_linear_q8row_mv1_wide");
        p_lin_q8_mv    = cx->pipeline(lib_codecs, "ink_linear_q8row_mv");
        p_lin_q8_mm8   = cx->pipeline(lib_codecs, "ink_linear_q8row_mm8");
        p_lin_q8_mm    = cx->pipeline(lib_codecs, "ink_linear_q8row_mm");
        p_lin_f32      = cx->pipeline(lib_codecs, "ink_linear_f32");
        p_lin_f32_mm   = cx->pipeline(lib_codecs, "ink_linear_f32_mm");
        p_lin_f32_exact_mm = cx->pipeline(lib_codecs, "ink_linear_f32_exact_mm");
        p_lin_bf16w    = cx->pipeline(lib_codecs, "ink_linear_bf16w");
        p_lin_bf16w_mm = cx->pipeline(lib_codecs, "ink_linear_bf16w_mm");
        p_lin_bf16w_exact_mm = cx->pipeline(lib_codecs, "ink_linear_bf16w_exact_mm");
        p_unemb_argmax_q8   = cx->pipeline(lib_codecs, "ink_unembed_argmax_q8row");
        p_unemb_argmax_bf16 = cx->pipeline(lib_codecs, "ink_unembed_argmax_bf16");
        p_unemb_argmax_sk6  = cx->pipeline(lib_codecs, "ink_unembed_argmax_sk6");
        p_argmax_part       = cx->pipeline(lib_codecs, "ink_argmax_part_reduce");
        p_unemb_argmax_m_q8   = cx->pipeline(lib_codecs, "ink_unembed_argmax_m_q8row");
        p_unemb_argmax_m_bf16 = cx->pipeline(lib_codecs, "ink_unembed_argmax_m_bf16");
        p_unemb_argmax_m_sk6  = cx->pipeline(lib_codecs, "ink_unembed_argmax_m_sk6");
        p_argmax_part_m       = cx->pipeline(lib_codecs, "ink_argmax_part_reduce_m");
        for (int f : {2, 3, 4, 5, 6, 8}) {
            p_lin_sk[f] = cx->pipeline(lib_codecs, "ink_linear_sk_mv_" + std::to_string(f));
        }
        p_lin_sk5_mm8   = cx->pipeline(lib_codecs, "ink_linear_sk5_mm8");
        p_lin_sk6_mm8   = cx->pipeline(lib_codecs, "ink_linear_sk6_mm8");
        p_lin_sf4_mv1   = cx->pipeline(lib_codecs, "ink_linear_sf4_mv1");
        p_lin_sf4_mv    = cx->pipeline(lib_codecs, "ink_linear_sf4_mv");
        p_unemb_topk_sk6_mm8 = cx->pipeline(lib_codecs, "ink_unembed_topk_sk6_mm8");
        p_unemb_topk_merge   = cx->pipeline(lib_codecs, "ink_unembed_topk_merge");
        p_moe_plan      = cx->pipeline(lib_codecs, "ink_moe_plan");
        p_moe_gu        = cx->pipeline(lib_codecs, "ink_moe_gu_situ");
        p_moe_dn        = cx->pipeline(lib_codecs, "ink_moe_dn");
        p_moe_gu_sk23   = cx->pipeline(lib_codecs, "ink_moe_gu_sk23");
        p_moe_gu_sk23_stg = cx->pipeline(lib_codecs, "ink_moe_gu_sk23_stg");
        p_moe_gu_sk23_lr  = cx->pipeline(lib_codecs, "ink_moe_gu_sk23_lr");
        p_moe_gu_sk23_mm  = cx->pipeline(lib_codecs, "ink_moe_gu_sk23_mm");
        p_moe_gu_sk23_mm_xstg = cx->pipeline(lib_codecs, "ink_moe_gu_sk23_mm_xstg");
        p_moe_dn_sk23   = cx->pipeline(lib_codecs, "ink_moe_dn_sk23");
        p_moe_dn_sk23_mm = cx->pipeline(lib_codecs, "ink_moe_dn_sk23_mm");
        p_moe_gu_sk23_mma = cx->pipeline(lib_codecs, "ink_moe_gu_sk23_mma");
        p_moe_dn_sk23_mma = cx->pipeline(lib_codecs, "ink_moe_dn_sk23_mma");
        p_moe_gu_sk23_sparse = cx->pipeline(lib_codecs, "ink_moe_gu_sk23_sparse");
        p_moe_gu_sk23_sparse_red = cx->pipeline(lib_codecs, "ink_moe_gu_sk23_sparse_reduce");
        p_moe_gu_sf4    = cx->pipeline(lib_codecs, "ink_moe_gu_sf4");
        p_moe_dn_sf4    = cx->pipeline(lib_codecs, "ink_moe_dn_sf4");
        p_moe_gu_mx8    = cx->pipeline(lib_codecs, "ink_moe_gu_mx8");
        p_moe_dn_mx8    = cx->pipeline(lib_codecs, "ink_moe_dn_mx8");
        p_moe_gu_sk2    = cx->pipeline(lib_codecs, "ink_moe_gu_sk2");
        p_moe_dn_sk2    = cx->pipeline(lib_codecs, "ink_moe_dn_sk2");
        p_moe_gu_sk3    = cx->pipeline(lib_codecs, "ink_moe_gu_sk3");
        p_moe_dn_sk3    = cx->pipeline(lib_codecs, "ink_moe_dn_sk3");
        p_moe_gu_sk4    = cx->pipeline(lib_codecs, "ink_moe_gu_sk4");
        p_moe_dn_sk4    = cx->pipeline(lib_codecs, "ink_moe_dn_sk4");
        p_moe_gu_sk5    = cx->pipeline(lib_codecs, "ink_moe_gu_sk5");
        p_moe_dn_sk5    = cx->pipeline(lib_codecs, "ink_moe_dn_sk5");
        p_moe_gu_mm_sf4 = cx->pipeline(lib_codecs, "ink_moe_gu_mm_sf4");
        p_moe_dn_mm_sf4 = cx->pipeline(lib_codecs, "ink_moe_dn_mm_sf4");
        p_moe_gu_mm_mx8 = cx->pipeline(lib_codecs, "ink_moe_gu_mm_mx8");
        p_moe_dn_mm_mx8 = cx->pipeline(lib_codecs, "ink_moe_dn_mm_mx8");
        p_moe_gu_mm_gen = cx->pipeline(lib_codecs, "ink_moe_gu_mm_gen");
        p_moe_dn_mm_gen = cx->pipeline(lib_codecs, "ink_moe_dn_mm_gen");
        p_moe_red8      = cx->pipeline(lib_codecs, "ink_moe_reduce8");
        p_moe_fused     = cx->pipeline(lib_codecs, "ink_moe_fused_sk23");

        // Detect homogeneous layers & per-layer codec bitmasks for zero-spill concurrent dispatch!
        const auto* ed_host = mod->expert_dev_buf.as<InkExpertDev>();
        for (int il = 0; il < mod->man.c.n_phys; ++il) {
            int g0 = ed_host[il * mod->man.c.n_experts].gu_code;
            int d0 = ed_host[il * mod->man.c.n_experts].dn_code;
            bool hg = true, hd = true;
            uint32_t gm = 0, dm = 0;
            for (int e = 0; e < mod->man.c.n_experts; ++e) {
                const auto& ed = ed_host[il * mod->man.c.n_experts + e];
                if (ed.gu_code != g0) hg = false;
                if (ed.dn_code != d0) hd = false;
                if (ed.gu_code < 32) gm |= (1u << ed.gu_code);
                if (ed.dn_code < 32) dm |= (1u << ed.dn_code);
            }
            layer_homog_gu[il] = hg ? g0 : -1;
            layer_homog_dn[il] = hd ? d0 : -1;
            layer_gu_mask[il] = gm;
            layer_dn_mask[il] = dm;
        }

        p_emb_bf16     = cx->pipeline(lib_ops, "ink_embed_bf16");
        p_emb_q8       = cx->pipeline(lib_ops, "ink_embed_q8row");
        p_attn_res_mix        = cx->pipeline(lib_ops, "ink_attn_res_mix");
        p_attn_res_mix_norm   = cx->pipeline(lib_ops, "ink_attn_res_mix_norm");
        p_ctrl_cat            = cx->pipeline(lib_ops, "ink_ctrl_cat_rms");
        p_ctrl_apply          = cx->pipeline(lib_ops, "ink_ctrl_apply_norm");
        p_ctrl_gf_64          = cx->pipeline(lib_ops, "ink_ctrl_gf_64");
        p_ctrl_gf_64_bf16     = cx->pipeline(lib_ops, "ink_ctrl_gf_64_bf16");
        p_ctrl_fuse_norm      = cx->pipeline(lib_ops, "ink_ctrl_fuse_norm");
        p_rms_norm            = cx->pipeline(lib_ops, "ink_rms_norm");
        p_add                 = cx->pipeline(lib_ops, "ink_add");
        p_axpby_lcd           = cx->pipeline(lib_ops, "ink_axpby_lcd");
        p_copy_f32            = cx->pipeline(lib_ops, "ink_copy_f32");
        p_zsloom_write        = cx->pipeline(lib_ops, "ink_zsloom_write");
        p_zsloom_inject       = cx->pipeline(lib_ops, "ink_zsloom_inject");
        p_kfold_loop          = cx->pipeline(lib_ops, "ink_kfold_loop");
        p_kfold_post          = cx->pipeline(lib_ops, "ink_kfold_post");
        p_lb_gemv_a           = cx->pipeline(lib_ops, "ink_lb_gemv_a");
        p_lb_gate_delta       = cx->pipeline(lib_ops, "ink_lb_gate_delta");
        p_lb_pre_a            = cx->pipeline(lib_ops, "ink_lb_pre_a");
        p_lb_pre_b            = cx->pipeline(lib_ops, "ink_lb_pre_b");
        p_sconv4_multi        = cx->pipeline(lib_ops, "ink_sconv4_multi");
        p_sconv4_attn_res     = cx->pipeline(lib_ops, "ink_sconv4_attn_res");
        p_moe_red8_sconv_add  = cx->pipeline(lib_ops, "ink_moe_red8_sconv_add");
        p_sconv4_pf           = cx->pipeline(lib_ops, "ink_sconv4_prefill_single");
        p_sconv4_pf_commit    = cx->pipeline(lib_ops, "ink_sconv4_prefill_commit");
        p_sconv4_tree         = cx->pipeline(lib_ops, "ink_sconv4_tree");
        p_sconv4_attn_res_tree = cx->pipeline(lib_ops, "ink_sconv4_attn_res_tree");
        p_sconv4_mlp_add_tree = cx->pipeline(lib_ops, "ink_sconv4_mlp_add_tree");
        p_sconv4_tree_commit  = cx->pipeline(lib_ops, "ink_sconv4_tree_commit");
        p_qr_clip_tau         = cx->pipeline(lib_ops, "ink_qr_clip_tau");
        p_kv_store_f16        = cx->pipeline(lib_ops, "ink_kv_norm_store_f16");
        p_kv_store_tree_f16   = cx->pipeline(lib_ops, "ink_kv_store_tree_f16");
        p_kv_tree_commit_f16  = cx->pipeline(lib_ops, "ink_kv_tree_commit_f16");
        p_qkvr_fused          = cx->pipeline(lib_ops, "ink_qkvr_fused");
        p_qkvr_fused_tree     = cx->pipeline(lib_ops, "ink_qkvr_fused_tree");
        p_relpos_gqa          = cx->pipeline(lib_ops, "ink_relpos_sink_gqa");
        p_relpos_gqa_splitk   = cx->pipeline(lib_ops, "ink_relpos_gqa_splitk");
        p_relpos_gqa_splitk_red = cx->pipeline(lib_ops, "ink_relpos_gqa_splitk_reduce");
        p_relpos_tree_gqa_splitk = cx->pipeline(lib_ops, "ink_relpos_tree_gqa_splitk");
        p_attn_tap_ref        = cx->pipeline(lib_ops, "ink_attn_tap_ref");
        p_router_topk8        = cx->pipeline(lib_ops, "ink_router_topk8");
        p_router_topk8_plan_m1 = cx->pipeline(lib_ops, "ink_router_topk8_plan_m1");
        p_softcap             = cx->pipeline(lib_ops, "ink_softcap_f32");
        p_argmax_rows         = cx->pipeline(lib_ops, "ink_argmax_rows");
        p_argmax_prob         = cx->pipeline(lib_ops, "ink_argmax_prob");
        p_topk_pass1          = cx->pipeline(lib_ops, "ink_topk_pass1");
        p_topk_merge          = cx->pipeline(lib_ops, "ink_topk_merge");

        p_dsp_mix         = cx->pipeline(lib_dspark, "dspark_mix_taps");
        p_dsp_ctx_kv      = cx->pipeline(lib_dspark, "dspark_ctx_kv_store");
        p_dsp_ctx_kv_tree = cx->pipeline(lib_dspark, "dspark_ctx_kv_store_tree");
        p_dsp_ctx_kv_tree_commit = cx->pipeline(lib_dspark, "dspark_ctx_kv_tree_commit");
        p_dsp_init_bf16   = cx->pipeline(lib_dspark, "dspark_init_block_bf16");
        p_dsp_init_q8     = cx->pipeline(lib_dspark, "dspark_init_block_q8row");
        p_dsp_qk_rope     = cx->pipeline(lib_dspark, "dspark_qk_norm_rope");
        p_dsp_attn        = cx->pipeline(lib_dspark, "dspark_block_attn");
        p_dsp_swiglu      = cx->pipeline(lib_dspark, "dspark_swiglu");
        p_dsp_mjoint_bf16 = cx->pipeline(lib_dspark, "dspark_markov_joint_bf16");
        p_dsp_mjoint_q8   = cx->pipeline(lib_dspark, "dspark_markov_joint_q8row");
        p_dsp_mjoint_tree_bf16 = cx->pipeline(lib_dspark, "dspark_markov_joint_tree_bf16");
        p_dsp_mjoint_tree_q8   = cx->pipeline(lib_dspark, "dspark_markov_joint_tree_q8row");
        p_dsp_mrnn        = cx->pipeline(lib_dspark, "dspark_markov_rnn_update");
        p_dsp_mrnn_tree   = cx->pipeline(lib_dspark, "dspark_markov_rnn_update_tree");
        p_dsp_add_bias    = cx->pipeline(lib_dspark, "dspark_add_bias");
        p_dsp_comb_s1     = cx->pipeline(lib_dspark, "dspark_combine_argmax_s1");
        p_dsp_comb_s2     = cx->pipeline(lib_dspark, "dspark_combine_argmax_s2");
        p_dsp_add_bias7     = cx->pipeline(lib_dspark, "dspark_add_bias_7");
        p_dsp_top512        = cx->pipeline(lib_dspark, "dspark_top512_shortlist");
        p_dsp_score512_bf16 = cx->pipeline(lib_dspark, "dspark_score_512_bf16");
        p_dsp_score512_q8   = cx->pipeline(lib_dspark, "dspark_score_512_q8row");
        p_dsp_score512_sk6  = cx->pipeline(lib_dspark, "dspark_score_512_sk6");
        p_dsp_score512_red  = cx->pipeline(lib_dspark, "dspark_score_512_reduce");
        p_dsp_build_meff_q8 = cx->pipeline(lib_dspark, "dspark_build_meff_q8");
        p_dsp_meff_argmax_q8 = cx->pipeline(lib_dspark, "dspark_meff_argmax_q8");
        p_dsp_meff_argmax2_q8 = cx->pipeline(lib_dspark, "dspark_meff_argmax2_q8");
        p_dsp_meff_gumbelscan_q8 = cx->pipeline(lib_dspark, "dspark_meff_gumbelscan_q8");
        p_dsp_qsum_red        = cx->pipeline(lib_dspark, "dspark_qsum_reduce");
        p_dsp_qnorm_apply     = cx->pipeline(lib_dspark, "dspark_qnorm_apply");
        p_dsp_margin2_red    = cx->pipeline(lib_dspark, "dspark_margin2_reduce");
        p_dsp_meff_top8scan_q8 = cx->pipeline(lib_dspark, "dspark_meff_top8scan_q8");
        p_dsp_top8_reduce      = cx->pipeline(lib_dspark, "dspark_top8_reduce");
        p_dsp_meff_top3_q8  = cx->pipeline(lib_dspark, "dspark_meff_top3_q8");
        p_dsp_top3_red      = cx->pipeline(lib_dspark, "dspark_top3_reduce");
        p_dsp_meff_top4_q8  = cx->pipeline(lib_dspark, "dspark_meff_top4_q8");
        p_dsp_beam4_init_s1 = cx->pipeline(lib_dspark, "dspark_beam4_init_s1");
        p_dsp_mjoint_beam4_bf16 = cx->pipeline(lib_dspark, "dspark_markov_joint_beam4_bf16");
        p_dsp_mjoint_beam4_q8   = cx->pipeline(lib_dspark, "dspark_markov_joint_beam4_q8row");
        p_dsp_mrnn_beam4        = cx->pipeline(lib_dspark, "dspark_markov_rnn_update_beam4");
        p_dsp_meff_beam4_top2_q8 = cx->pipeline(lib_dspark, "dspark_meff_beam4_top2_q8");
        p_dsp_beam4_select       = cx->pipeline(lib_dspark, "dspark_beam4_select");
        p_vsl_remap              = cx->pipeline(lib_dspark, "ink_vsl_remap");

        // vocab-shortlist id table upload (crop row -> original token id), unified memory so both
        // the remap kernel and host code read the same copy. Inactive mode: never allocated.
        if (vsl.active) {
            bd_vsl_ids = cx->alloc((size_t)vsl.n() * sizeof(int32_t));
            if (bd_vsl_ids.ptr) {
                std::memcpy(bd_vsl_ids.ptr, vsl.ids.data(), (size_t)vsl.n() * sizeof(int32_t));
            } else {
                err = "vocab shortlist: no memory for the id table";
                return false;
            }
        }

        // Allocate KV caches & ShortConv state pools (WorkingSet-aware auto-ctx sizing for 16/24/32 GB Mac M1/M2/M3/M4!)
        const auto& c = mod->man.c;
        if (getenv("INK_DFLASH_LAYOUT")) for (const char* name : {"model.llm.embed.weight", "model.llm.embed_norm.weight", "model.llm.unembed.weight"}) {
            const auto& t = mod->man.get(name);
            fprintf(stderr, "probe_tensor %s %s %llu %lld %lld %d %d\n", name, fmt_name(t.fmt), (unsigned long long)(mod->sec1_off+t.off), (long long)t.rows(), (long long)t.cols(), vn, c.vocab_padded);
        }
        {
            const uint64_t ws_lim = cx->recommended_working_set();
            const uint64_t cur_alloc = cx->allocated();
            if (ws_lim > (4ull << 30)) {
                const uint64_t os_headroom = (ws_lim <= (14ull << 30)) ? (1024ull << 20) : (1536ull << 20);
                // SWA KV (40 visits) + ShortConv + workspaces + compact DSpark SWA layers (0 & 2)
                const size_t swa_kv_b = 40ul * (size_t)max_slots * (size_t)swa_ring * c.n_kv * c.head_dim * 4ul;
                const size_t sc_b = (size_t)c.n_visits * (size_t)max_slots * 3ul * (2ul * c.n_kv * c.head_dim + 2ul * c.hidden) * 4ul;
                const size_t ws_b = 512ull << 20;
                const uint64_t fixed_need = cur_alloc + swa_kv_b + sc_b + ws_b + os_headroom;
                const size_t per_pos_glob = (8ul + (use_dspark ? 1ul : 0ul)) * (size_t)max_slots * c.n_kv * c.head_dim * 4ul;
                if (ws_lim > fixed_need && per_pos_glob > 0) {
                    const int fit_ctx = (int)std::min<uint64_t>((uint64_t)max_ctx, ((ws_lim - fixed_need) / per_pos_glob) & ~63ull);
                    if (fit_ctx < max_ctx) {
                        const int clamped = std::max(1024, fit_ctx);
                        fprintf(stderr, "[ink_metal] WorkingSet-aware auto-ctx: %d -> %d (alloc=%.2f GiB / workSet=%.2f GiB)\n",
                                max_ctx, clamped, cur_alloc / 1073741824.0, ws_lim / 1073741824.0);
                        max_ctx = clamped;
                    }
                } else if (ws_lim <= fixed_need) {
                    if (max_batch > 256) max_batch = 256;
                    if (max_ctx > 4096) {
                        fprintf(stderr, "[ink_metal] Tight Unified WorkingSet (alloc=%.2f GiB / workSet=%.2f GiB): clamping ctx %d -> 4096\n",
                                cur_alloc / 1073741824.0, ws_lim / 1073741824.0, max_ctx);
                        max_ctx = 4096;
                    }
                }
            }
        }
        // SWA ring width: swa_win + max_batch (64-aligned) so chunked prefill never overwrites visible keys (upstream #7098)
        {
            const int win = c.swa_win;
            int ring = win + std::max(max_batch, 64);
            if (const char* ev = std::getenv("STRATA_INK_SWA_RING")) {
                const int v = std::atoi(ev);
                if (v >= win) ring = v;
            }
            ring = ((ring + 63) / 64) * 64;
            if (ring > max_ctx) ring = max_ctx;
            swa_ring = std::max(ring, std::min(win, max_ctx));
            swa_span_cap = (swa_ring > win && swa_ring < max_ctx) ? (swa_ring - win) : 0;
        }
        // Slot budget clamp: KV + ShortConv scale linearly in max_slots at the ctx and ring width
        // settled above; an over-wide --parallel silently blew the working set (64 slots x 4096 ctx
        // needed ~21 GiB KV alone -> kIOGPUCommandBufferCallbackErrorOutOfMemory). Shrink slots to what
        // the budget fits. STRATA_INK_KV_MB pins the state budget (default: half the working set);
        // STRATA_INK_SLOTS pins the floor the clamp may not go below (default 8).
        {
            const uint64_t ws_lim = cx->recommended_working_set();
            uint64_t kv_budget = std::max<uint64_t>(1ull << 30, ws_lim / 2);
            if (const char* ev = std::getenv("STRATA_INK_KV_MB")) {
                const long v = std::atol(ev);
                if (v >= 256) kv_budget = (uint64_t)v << 20;
            }
            const int min_slots = [] { const char* e = std::getenv("STRATA_INK_SLOTS"); return e ? std::max(1, std::atoi(e)) : 8; }();
            // Exact mirror of the allocation loop below: per-visit stride is swa_ring for SWA
            // visits, max_ctx for global ones; K and V each n_kv*head_dim elements per slot
            // (2 B fp16, 1 B fp8).
            const uint64_t kv_elem_b = kv_fp8 ? 1ull : 2ull;
            uint64_t per_slot_b = 0;
            for (int v = 0; v < c.n_visits; ++v) {
                const int ip = c.phys_for_visit(v);
                const int stride = c.is_swa[ip] ? swa_ring : max_ctx;
                per_slot_b += 2ull * (uint64_t)stride * c.n_kv * c.head_dim * kv_elem_b;
            }
            per_slot_b += (uint64_t)c.n_visits * 3ull * (2ull * c.n_kv * c.head_dim + 2ull * c.hidden) * 4ull;
            const uint64_t want = per_slot_b * (uint64_t)max_slots;
            if (max_slots > 1 && want > kv_budget) {
                int fit = (int)std::min<uint64_t>((uint64_t)max_slots, kv_budget / std::max<uint64_t>(per_slot_b, 1));
                fit = std::max(fit, std::min(min_slots, max_slots));
                if (fit < max_slots) {
                    fprintf(stderr, "[ink_metal] KV/ShortConv budget clamp: slots %d -> %d (state %.1f GiB > budget %.1f GiB; STRATA_INK_KV_MB/STRATA_INK_SLOTS to override)\n",
                            max_slots, fit, want / 1073741824.0, kv_budget / 1073741824.0);
                    max_slots = fit;
                }
            }
        }
        kv_k.resize(c.n_visits);
        kv_v.resize(c.n_visits);
        visit_kv_stride.resize(c.n_visits);
        sc_hist_k.resize(c.n_visits);
        sc_hist_v.resize(c.n_visits);
        sc_hist_attn.resize(c.n_visits);
        sc_hist_mlp.resize(c.n_visits);
        sc_ring_k.resize(c.n_visits);
        sc_ring_v.resize(c.n_visits);
        sc_ring_attn.resize(c.n_visits);
        sc_ring_mlp.resize(c.n_visits);
        tree_k.resize(c.n_visits);
        tree_v.resize(c.n_visits);

        size_t kv_bytes_tot = 0, sc_bytes_tot = 0;
        for (int v = 0; v < c.n_visits; ++v) {
            const int ip = c.phys_for_visit(v);
            const int stride = c.is_swa[ip] ? swa_ring : max_ctx;
            visit_kv_stride[v] = stride;
            const size_t kvb = (size_t)max_slots * stride * c.n_kv * c.head_dim * (kv_fp8 ? sizeof(uint8_t) : sizeof(uint16_t));
            kv_k[v] = cx->alloc(kvb);
            kv_v[v] = cx->alloc(kvb);
            kv_bytes_tot += 2 * kvb;
            const size_t tkvb = 32ul * c.n_kv * c.head_dim * sizeof(uint16_t);
            tree_k[v] = cx->alloc(tkvb);
            tree_v[v] = cx->alloc(tkvb);

            const size_t sc_kv = (size_t)max_slots * 3 * (c.n_kv * c.head_dim) * sizeof(float);
            const size_t sc_d  = (size_t)max_slots * 3 * c.hidden * sizeof(float);
            sc_hist_k[v]    = cx->alloc(sc_kv);
            sc_hist_v[v]    = cx->alloc(sc_kv);
            sc_hist_attn[v] = cx->alloc(sc_d);
            sc_hist_mlp[v]  = cx->alloc(sc_d);
            sc_ring_k[v]    = cx->alloc(32ul * (c.n_kv * c.head_dim) * sizeof(float));
            sc_ring_v[v]    = cx->alloc(32ul * (c.n_kv * c.head_dim) * sizeof(float));
            sc_ring_attn[v] = cx->alloc(32ul * c.hidden * sizeof(float));
            sc_ring_mlp[v]  = cx->alloc(32ul * c.hidden * sizeof(float));
            sc_bytes_tot += 2 * sc_kv + 2 * sc_d;
        }
        b_tree_parent   = cx->alloc(32 * sizeof(int32_t));
        b_tree_anc_mask = cx->alloc(32 * sizeof(uint32_t));
        b_tree_path     = cx->alloc(32 * sizeof(int32_t));

        // Workspace buffers
        const size_t D = (size_t)c.hidden;
        const size_t MB = (size_t)max_batch;
        b_slot_ids     = cx->alloc(MB * 4);
        b_pos          = cx->alloc(MB * 4);
        b_tok_ids      = cx->alloc(MB * 4);
        b_is_img       = cx->alloc(MB);
        b_img_emb      = cx->alloc(MB * D * 4);
        b_active_slots = cx->alloc((size_t)max_slots * 4);
        b_slot_tok_off = cx->alloc((size_t)max_slots * 4);
        b_slot_tok_cnt = cx->alloc((size_t)max_slots * 4);
        b_slot_tok_idx = cx->alloc(MB * 4);

        b_cur       = cx->alloc(MB * D * 4);
        b_res       = cx->alloc(MB * D * 4);
        b_blocks    = cx->alloc(6 * MB * D * 4);
        b_prelude   = cx->alloc(MB * D * 4);
        b_bank_blk  = cx->alloc(2 * MB * D * 4);
        b_bank_out  = cx->alloc(MB * D * 4);
        b_lcd_h1    = cx->alloc(MB * D * 4);
        b_msgs      = cx->alloc(4 * MB * D * 4);
        b_in3       = cx->alloc(3 * MB * D * 4);
        b_cat       = cx->alloc(3 * MB * 2 * D * 4);
        b_ctrl_gate = cx->alloc(3 * MB * c.gate_rank * 4);

        // ctrlgate pass-bias sidecar: always allocated (zeroed); filled when a
        // folded bias table is provided via runner init's ctrlgate_bias_path.
        b_ctrlgate_bias = cx->alloc((size_t)4 * 12 * 2 * 2 * 2304 * 4);

        // ctrlgate pass-bias fold (opt-in): --ctrlgate-bias / INK_CTRLGATE_BIAS,
        // a safetensors with one fp32 tensor `bias` [4,12,2,2,2304] in the
        // training bank's layout (see terminal/tools/ctrlgate_fold.py). Loaded
        // once; the controller kernels add it to the pre-tanh logits on
        // messaged passes. A load failure of an explicitly requested file is
        // fatal to init (never silently degrade to baseline).
        {
            std::string bias_path = ctrlgate_bias_path;
            if (bias_path.empty()) {
                if (const char* e = std::getenv("INK_CTRLGATE_BIAS")) bias_path = e;
            }
            if (!bias_path.empty()) {
                std::string berr;
                if (!load_ctrlgate_bias(bias_path, berr)) {
                    err = "ctrlgate-bias: " + berr;
                    return false;
                }
            }
        }

        // LoopBridge KV fold sidecar (opt-in): INK_LOOPBRIDGE=<safetensors> with the four
        // kv_maps tensors of the LoopBridge adapter (kv_maps.k_loop.2 [2,2,3,8,128,128],
        // kv_maps.v_loop.2, kv_maps.k_post.2 [1,8,128,128], kv_maps.v_post.2, all F32).
        // Once loaded, every prefill->decode transition of a slot triggers the one-shot
        // cross-pass KV fold + SWA/ShortConv tail-pairing copy (see emit_loopbridge_fold).
        // fp16 KV only: fp8 stores would lose the fp32-accumulate contract, so fp8 + an
        // explicit adapter is a hard error instead of a silent quality regression.
        lb_seen_prefill.assign((size_t)max_slots, 0);
        lb_folded.assign((size_t)max_slots, 0);

        // INK_PREFILL_KV_MODE (yoco-prefill P1, research/yoco-prefill-design.md §3(b)):
        //   zero   (default) — skipped-pass KV/conv slots keep stale content (the existing
        //          INK_PREFILL_PASSES behavior, bitwise unchanged);
        //   memcpy — after pure prefill, copy the LAST EXECUTED prefill pass's KV rows and
        //          loop-core ShortConv state into the skipped pass slots (once per slot,
        //          at the prefill->decode boundary). Byte copies: dtype-agnostic (fp16/fp8).
        // Active only when INK_PREFILL_PASSES reduces the pass count below the trained one;
        // otherwise replication is a no-op contract and never fires. With INK_LOOPBRIDGE the
        // fold owns the pass-KV redistribution, so the memcpy replication is skipped.
        pkv_seen_prefill.assign((size_t)max_slots, 0);
        pkv_replicated.assign((size_t)max_slots, 0);
        {
            const char* kv_mode = std::getenv("INK_PREFILL_KV_MODE");
            if (kv_mode && kv_mode[0]) {
                if (!std::strcmp(kv_mode, "memcpy")) {
                    pkv_memcpy_active = true;
                } else if (std::strcmp(kv_mode, "zero")) {
                    err = std::string("INK_PREFILL_KV_MODE: unknown mode '") + kv_mode + "' (want zero|memcpy)";
                    return false;
                }
            }
            const char* pp = std::getenv("INK_PREFILL_PASSES");
            const int ppv = pp ? std::atoi(pp) : 0;
            if (pkv_memcpy_active && !(ppv >= 1 && ppv < c.num_passes)) {
                pkv_memcpy_active = false;
                std::fprintf(stderr, "[ink PREFILL-KV] memcpy mode ignored: INK_PREFILL_PASSES=%s does not reduce prefill passes (trained %d)\n",
                             pp ? pp : "<unset>", c.num_passes);
            } else if (pkv_memcpy_active) {
                pkv_src_pass = ppv - 1;
            }
        }
        {
            std::string lb_path;
            if (const char* e = std::getenv("INK_LOOPBRIDGE")) lb_path = e;
            if (!lb_path.empty()) {
                if (kv_fp8) {
                    err = "loopbridge: INK_LOOPBRIDGE requires fp16 KV cache (kv_fp8 mode unsupported)";
                    return false;
                }
                if (c.num_passes != 3 || c.n_kv != 8 || c.head_dim != 128 ||
                    (c.core_end - c.core_start) != 12) {
                    err = "loopbridge: adapter contract is fixed-3-pass, 12-layer loop core, n_kv=8, head_dim=128";
                    return false;
                }
                {
                    // The adapter's k_loop off dimension is sized for exactly TWO in-loop
                    // globals (L11->0, L17->1) and the post map for coda globals (L23).
                    int inloop_g = 0, post_g = 0;
                    for (int ip = c.core_start; ip < c.core_end; ++ip) if (!c.is_swa[ip]) ++inloop_g;
                    for (int ip = c.core_end; ip < c.n_phys; ++ip) if (!c.is_swa[ip]) ++post_g;
                    if (inloop_g != 2 || post_g != 1) {
                        err = "loopbridge: layer pattern mismatch (want exactly 2 in-loop + 1 post-loop global; got " +
                              std::to_string(inloop_g) + "/" + std::to_string(post_g) + ")";
                        return false;
                    }
                }
                std::string lberr;
                if (!load_loopbridge_adapter(lb_path, lberr)) {
                    err = "loopbridge: " + lberr;
                    return false;
                }
                if (!std::getenv("INK_DECODE_PASSES") || std::atoi(std::getenv("INK_DECODE_PASSES")) != 2) {
                    std::fprintf(stderr, "[ink loopbridge] WARNING: INK_DECODE_PASSES is not 2 - the fold rebuilds pass-0/1 KV "
                                 "but decode still runs %d passes; pass-2 decode reads unfolded prefill rows. "
                                 "Set INK_DECODE_PASSES=2 for the trained m=3/n=2 contract.\n", c.num_passes);
                }
            }
        }

        // LoopBridge owns the redistribution of the same pass slots when its adapter is
        // active. The adapter load above is what sets has_loopbridge, so this conflict can
        // only be resolved here, not in the env validation block.
        if (pkv_memcpy_active && has_loopbridge) {
            pkv_memcpy_active = false;
            std::fprintf(stderr, "[ink PREFILL-KV] memcpy mode ignored: INK_LOOPBRIDGE fold owns pass-KV redistribution\n");
        }
        if (pkv_memcpy_active) {
            std::fprintf(stderr, "[ink PREFILL-KV] memcpy replication active: prefill passes=%d, pass-%d KV+conv copied to skipped pass slots at prefill->decode boundary\n",
                         pkv_src_pass + 1, pkv_src_pass);
        }

        b_q         = cx->alloc(MB * (c.n_head * c.head_dim) * 4);
        b_k_raw     = cx->alloc(MB * (c.n_kv * c.head_dim) * 4);
        b_v_raw     = cx->alloc(MB * (c.n_kv * c.head_dim) * 4);
        b_k         = cx->alloc(MB * (c.n_kv * c.head_dim) * 4);
        b_v         = cx->alloc(MB * (c.n_kv * c.head_dim) * 4);
        b_r         = cx->alloc(MB * (c.n_head * c.d_rel) * 4);
        b_kd_taps   = cx->alloc(MB * 32 * 4);
        b_vd_taps   = cx->alloc(MB * 32 * 4);
        b_sinks        = cx->alloc(MB * c.n_head * 4);
        b_gate_attn    = cx->alloc(MB * (c.n_head * c.head_dim) * 4);
        b_attn_out     = cx->alloc(MB * (c.n_head * c.head_dim) * 4);
        zsl_cfg = ink2::zsl::parse_env();
        if (zsl_cfg.active()) {
            if (c.n_head != ink2::zsl::kHeads || c.head_dim != ink2::zsl::kHeadDim ||
                c.num_passes != ink2::zsl::kPasses || (c.core_end - c.core_start) != ink2::zsl::kCoreLen) {
                std::fprintf(stderr, "[ink ZSLOOM] model geometry %dx%dx%dpx%dL does not match the probe contract (%dx%dx%dx%d) — probe INACTIVE\n",
                             c.n_head, c.head_dim, c.num_passes, c.core_end - c.core_start,
                             ink2::zsl::kHeads, ink2::zsl::kHeadDim, ink2::zsl::kPasses, ink2::zsl::kCoreLen);
                zsl_cfg.mode = ink2::zsl::kOff;
            } else {
                b_zsl_reg   = cx->alloc((size_t)max_slots * ink2::zsl::kPasses * ink2::zsl::kCoreLen * ink2::zsl::kHeads * ink2::zsl::kHeadDim * 4);
                b_zsl_wmask = cx->alloc(MB * 4);
                std::fprintf(stderr, "[ink ZSLOOM] loom-zeroshot probe active: mode=%d alpha=%.4g pick=%s (injects=%d)\n",
                             (int)zsl_cfg.mode, zsl_cfg.alpha, zsl_cfg.pick == ink2::zsl::kUniform ? "uniform" : "middle",
                             (int)zsl_cfg.injects());
            }
        }
        b_attn_part_o  = cx->alloc(32ul * c.n_head * 8ul * c.head_dim * 4);
        b_attn_part_ml = cx->alloc(32ul * c.n_head * 8ul * 2ul * 4);
        b_attn_tap      = cx->alloc((size_t)kTapMaxSlots * kTapRowCap * c.n_head * swa_ring * 4);
        b_attn_tap_sink = cx->alloc((size_t)kTapMaxSlots * kTapRowCap * c.n_head * 4);
        b_wo_raw       = cx->alloc(MB * D * 4);
        b_wo        = cx->alloc(MB * D * 4);

        b_mlp_in    = cx->alloc(MB * D * 4);
        b_r_logits  = cx->alloc(MB * c.n_experts * 4);
        b_topk_idx  = cx->alloc(MB * c.top_k * 4);
        b_topk_w    = cx->alloc(MB * c.top_k * 4);
        b_topk_trace = cx->alloc((size_t)c.n_visits * MB * c.top_k * 4);   // INK_TRACE_EXPERTS: per-visit topk capture
        b_moe_uexp  = cx->alloc(c.n_experts * 4);
        b_moe_uoff  = cx->alloc(c.n_experts * 4);
        b_moe_ucnt  = cx->alloc(c.n_experts * 4);
        b_moe_pairs = cx->alloc(MB * c.top_k * 4);
        b_moe_meta  = cx->alloc(27 * 4);   // +meta[14..19]: MMA gu/dn grids; +meta[20..25]: sparse gu/reduce grids; meta[26]: sparse pair stride (INK_MOE_SPARSE)
        b_moe_tiles = cx->alloc((MB * c.top_k / 32 + 256) * 8);
        b_moe_h     = cx->alloc(MB * c.top_k * c.inter * 4);
        {   // INK_MOE_SPARSE gu K-split partials [part][pair<P<=MB*top_k][col][gate,up].
            // Rows-unified plane across all batch widths (sparse-column-numerics.md G1 fix):
            // capacity must cover the worst-case pid space, allocated only when the env gate
            // is set so the default binary pays nothing.
            static const bool sparse_env = std::getenv("INK_MOE_SPARSE") != nullptr
                && std::string(std::getenv("INK_MOE_SPARSE")) != "0";
            const size_t cap_pairs = sparse_env ? (MB * (size_t)c.top_k) : 1ul;
            b_moe_hpart = cx->alloc(2ul * cap_pairs * 2304ul * 4);
        }
        b_moe_yp    = cx->alloc(MB * c.top_k * D * 4);
        b_moe_done  = cx->alloc(9504 * 4);  // fused gu+dn v2: 132 counters + park[128*72] slots
        b_moe_raw   = cx->alloc(MB * D * 4);
        b_moe_out   = cx->alloc(MB * D * 4);

        b_h_out     = cx->alloc(MB * D * 4);
        b_h_norm    = cx->alloc(MB * D * 4);
        b_h_gather  = cx->alloc(64ul * D * 4);
        // Logits buffer: up to min(max_batch, 64) rows simultaneously (prefill uses last-token-only mode!)
        b_logits    = cx->alloc((size_t)std::min(max_batch, 64) * c.vocab_padded * 4);
        b_argmax    = cx->alloc(MB * 4);
        b_argmax_p  = cx->alloc(MB * 4);
        bd_tk_fin   = cx->alloc((size_t)MB * 4);   // per-logits-row finite flags for the fused unembed paths (#879)
        b_ee_norm   = cx->alloc(MB * D * 4);
        bd_part_val = cx->alloc(16ul * 16384ul * 4);
        bd_part_idx = cx->alloc(16ul * 16384ul * 4);
        b_taps4     = cx->alloc(4 * MB * D * 4);
        b_htap      = cx->alloc(20 * MB * D * 4);   // slots 0-3 legacy visits, 4-6 pass exits, 8-19 INK_TAP_VISITS sweep
        // INK_QKV_TAP probe buffer: per-visit concatenated raw q/k/v projection outputs (M==1 only).
        // Row 0 suffices because the capture is gated to M==1 (no M_stride indexing).
        b_qkvtap    = cx->alloc((size_t)c.n_visits * ((size_t)c.n_head * c.head_dim + 2 * (size_t)c.n_kv * c.head_dim) * 4);
        // INK_ACTCAP probe buffer: per-visit [3 slots, D] capture of the final normalized rows
        // in b_in3 as consumed by the attention projections (M==1 only; row 0 per slot).
        b_actcap    = cx->alloc((size_t)c.n_visits * 3 * D * 4);
        b_xq        = cx->alloc((size_t)3 * MB * D);        // int8 bytes
        b_xqs       = cx->alloc((size_t)3 * MB * 4);        // fp32 scales

        if (use_dspark) {
            const size_t dtkv = 32ul * c.n_kv * c.head_dim * sizeof(uint16_t);
            for (int l = 0; l < 3; ++l) {
                // SWA-1025 ring with a +63 entry margin (64-aligned like the trunk ring).
                // swa-ring audit 2026-12-03: stride == win gave ZERO slack — after a rejected
                // speculative chain at pos >= win, the drafter context window's leftmost column
                // read the rejected draft's KV for one step before self-healing. Output correctness
                // was never at risk (greedy argmax verify is provenance-agnostic), but the acceptance
                // rate took a small hit on every post-wrap rejection. Cost of the margin:
                // 2 layers x max_slots x 63 rows x 8 x 128 x 2B ~= 4MB at 32 slots.
                const int dstride = c.dspark_swa_win + 63;
                dsp_kv_stride[l] = c.dspark_is_swa[l] ? std::min(max_ctx, dstride) : max_ctx;
                const size_t dkv = (size_t)max_slots * (size_t)dsp_kv_stride[l] * c.n_kv * c.head_dim * sizeof(uint16_t);
                dsp_ctx_k[l] = cx->alloc(dkv);
                dsp_ctx_v[l] = cx->alloc(dkv);
                dsp_tree_k[l] = cx->alloc(dtkv);
                dsp_tree_v[l] = cx->alloc(dtkv);
            }
            bd_tree_states = cx->alloc(9ul * 256ul * sizeof(float));  // [0..7] main states + [8] branch scratch state
            bd_tree_top3_i = cx->alloc(7ul * 3ul * sizeof(int32_t));
            bd_tree_top3_v = cx->alloc(7ul * 3ul * sizeof(float));
            bd_tree_btoks  = cx->alloc(8ul * 8ul * sizeof(int32_t));  // up to 8 branches x 8 tokens
            bd_beam_st_in  = cx->alloc(4ul * 256ul * sizeof(float));
            bd_beam_st_out = cx->alloc(4ul * 256ul * sizeof(float));
            bd_beam_lat    = cx->alloc(4ul * 256ul * sizeof(float));
            bd_beam_joint  = cx->alloc(4ul * 5120ul * sizeof(float));
            bd_beam_rproj  = cx->alloc(4ul * 768ul * sizeof(float));
            bd_beam_toks   = cx->alloc(4ul * sizeof(int32_t));
            bd_beam_logp   = cx->alloc(4ul * sizeof(float));
            bd_beam_pidx   = cx->alloc(4ul * sizeof(int32_t));
            bd_beam_pool   = cx->alloc(52ul * sizeof(DspPoolNodeHost));
            dsp_frnn_slot = cx->alloc((size_t)max_slots * D * 4);
            dsp_frnn_tmp  = cx->alloc(MB * D * 4);

            bd_cur         = cx->alloc(8 * D * 4);
            bd_res         = cx->alloc(8 * D * 4);
            bd_h           = cx->alloc(8 * D * 4);
            bd_q           = cx->alloc(8 * 3072 * 4);
            bd_k           = cx->alloc(8 * 1024 * 4);
            bd_v           = cx->alloc(8 * 1024 * 4);
            bd_ao          = cx->alloc(8 * 3072 * 4);
            bd_proj        = cx->alloc(8 * D * 4);
            bd_mg          = cx->alloc(8 * 9216 * 4);
            bd_mu          = cx->alloc(8 * 9216 * 4);
            bd_mh          = cx->alloc(8 * 9216 * 4);
            bd_logits      = cx->alloc(c.vocab_padded * 4);
            bd_comb        = cx->alloc(D * 4);
            bd_state       = cx->alloc(256 * 4);
            bd_joint       = cx->alloc(5120 * 4);
            bd_rproj       = cx->alloc(768 * 4);
            bd_latent      = cx->alloc(256 * 4);
            bd_corr        = cx->alloc(D * 4);
            bd_tok_chain   = cx->alloc(8 * 4);
            bd_dcut_margin = cx->alloc(8 * 4);
            if (use_draft_top8) {
                // final slices first, then scan-partial scratch (see dispatch offsets):
                //   v/i: [8 steps][8] finals at 0, partials at +8*8 entries, nparts*8 each
                //   t8sum: [8 steps][2] finals at 0, partials at +8*2 entries, nparts*2 each
                bd_top8_v = cx->alloc((8ul * 8 + 16384ul * 8) * 4);
                bd_top8_i = cx->alloc((8ul * 8 + 16384ul * 8) * 4);
                bd_t8sum  = cx->alloc((8ul * 2 + 16384ul * 2) * 4);
                for (int si = 0; si < 64; ++si) draft_slot_plen[si] = -1;
            }
            bd_cand_val    = cx->alloc(7ul * 512ul * sizeof(float));
            bd_cand_idx    = cx->alloc(7ul * 512ul * sizeof(int32_t));
            if (use_draft_latent) {
                // 8 slots x 256 fp32; slots 0..n_steps-1 hold chain steps s=1..n_steps
                // (slot s-1 <- mrnn output of step s). 8 KiB, trivially cheap.
                bd_latent_steps = cx->alloc(8ul * 256ul * sizeof(float));
            }
            if (use_dspark_sampled) {
                // dense corrected z rows for the sampled chain scan; width follows the
                // backend logits rows (crop width under vocab shortlist, full otherwise).
                bd_qrows = cx->alloc(7ul * (size_t)vn * sizeof(float));
                bd_qn_part = cx->alloc(16384ul * 2 * sizeof(float));
                bd_qn_stat = cx->alloc(7ul * 2 * sizeof(float));
            }

            // Precompute EXACT low-rank M_eff = unembed @ hidden_out.weight [V, 256] as Q8_ROW (~52 MiB, ~12 ms at init)!
            const auto& uti = mod->man.get("model.llm.unembed.weight");
            const auto& hti = mod->man.get_d("dspark.markov_head.hidden_out.weight");
            if ((uti.fmt == FMT_BF16 || uti.fmt == FMT_Q8ROW || uti.fmt == FMT_S6) &&
                (hti.fmt == FMT_F32 || hti.fmt == FMT_BF16 || hti.fmt == FMT_Q8ROW) &&
                hti.rows() == (uint64_t)D && hti.cols() == 256ul) {
                bd_meff_sc = cx->alloc((size_t)vn * sizeof(float));
                bd_meff_q  = cx->alloc((size_t)vn * 256ul);
                mtl::Buffer w_hout_t = cx->alloc(256ul * D * sizeof(uint16_t));
                uint16_t* dst_t = w_hout_t.as<uint16_t>();
                auto f32_to_f16 = [](float f) -> uint16_t {
                    __fp16 h = (__fp16)f;
                    uint16_t u;
                    std::memcpy(&u, &h, 2);
                    return u;
                };
                const uint8_t* hraw = mod->base + mod->sec1_off + hti.off;
                for (int d = 0; d < (int)D; ++d) {
                    if (hti.fmt == FMT_F32) {
                        const float* rp = reinterpret_cast<const float*>(hraw) + (size_t)d * 256;
                        for (int r = 0; r < 256; ++r) dst_t[(size_t)r * D + d] = f32_to_f16(rp[r]);
                    } else if (hti.fmt == FMT_BF16) {
                        const uint16_t* rp = reinterpret_cast<const uint16_t*>(hraw) + (size_t)d * 256;
                        for (int r = 0; r < 256; ++r) {
                            uint32_t bits = (uint32_t)rp[r] << 16;
                            float fv; std::memcpy(&fv, &bits, 4);
                            dst_t[(size_t)r * D + d] = f32_to_f16(fv);
                        }
                    } else {
                        const float sc = reinterpret_cast<const float*>(hraw)[d];
                        const int8_t* rp = reinterpret_cast<const int8_t*>(hraw + (size_t)D * 4) + (size_t)d * 256;
                        for (int r = 0; r < 256; ++r) dst_t[(size_t)r * D + d] = f32_to_f16((float)rp[r] * sc);
                    }
                }
                int ufmt = (uti.fmt == FMT_BF16) ? 0 : (uti.fmt == FMT_Q8ROW) ? 1 : 2;
                mtl::Dispatch dm;
                dm.p = &p_dsp_build_meff_q8;
                dm.grid[0] = (uint32_t)((vn + 15) / 16);
                dm.tg[0] = 256;
                dm.args = {mod->tw("model.llm.unembed.weight"), mtl::Arg::B(w_hout_t),
                           mtl::Arg::B(bd_meff_sc), mtl::Arg::B(bd_meff_q),
                           mtl::Arg::V(vn), mtl::Arg::V(c.vocab_padded), mtl::Arg::V(ufmt)};
                std::vector<mtl::Dispatch> one; one.push_back(std::move(dm));
                tl_run_graph(one);
                use_dspark_meff = true;
            }
        }

        // Lazy on-demand Vision loading (saves ~900 MiB wired workingSet on 16/32 GB Macs during text-only chat!)
        pending_vision_path = vision_path;

        // Optional Metal 4 Neural Accelerator (mpp::tensor_ops::matmul2d) pipelines & FP16 cache!
        if (lib_mpp >= 0) {
            use_mpp = true;
            p_mpp_f32_to_f16    = cx->pipeline(lib_mpp, "ink_mpp_f32_to_f16");
            p_mpp_bf16_to_f16   = cx->pipeline(lib_mpp, "ink_mpp_bf16_to_f16");
            p_mpp_q8_to_f16     = cx->pipeline(lib_mpp, "ink_mpp_q8row_to_f16");
            p_mpp_sk_to_f16     = cx->pipeline(lib_mpp, "ink_mpp_sk_to_f16");
            p_mpp_sf4_to_f16    = cx->pipeline(lib_mpp, "ink_mpp_sf4_to_f16");
            p_mpp_mm_16_64      = cx->pipeline(lib_mpp, "ink_mpp_mm_f16_16_64_4");
            p_mpp_mm_32_64      = cx->pipeline(lib_mpp, "ink_mpp_mm_f16_32_64_4");
            p_mpp_mm_64_64      = cx->pipeline(lib_mpp, "ink_mpp_mm_f16_64_64_4");
            p_mpp_mm_64_128     = cx->pipeline(lib_mpp, "ink_mpp_mm_f16_64_128_4");
            p_mpp_mm_128_64     = cx->pipeline(lib_mpp, "ink_mpp_mm_f16_128_64_4");
            p_mpp_split_qrsg    = cx->pipeline(lib_mpp, "ink_mpp_split_qrsg");
            p_mpp_split_kv      = cx->pipeline(lib_mpp, "ink_mpp_split_kv_dyn");
            p_mpp_ctrl_fuse_gf  = cx->pipeline(lib_mpp, "ink_mpp_ctrl_fuse_gf_norm");
            p_mpp_moe_plan       = cx->pipeline(lib_mpp, "ink_mpp_moe_plan");
            p_mpp_moe_gather     = cx->pipeline(lib_mpp, "ink_mpp_moe_gather");
            const char* ctags[3] = {"sf4", "mx8", "gen"};
            const char* btags[4] = {"16", "32", "64", "128"};
            for (int ci = 0; ci < 3; ++ci) {
                for (int bi = 0; bi < 4; ++bi) {
                    p_mpp_moe_gu_dir[ci][bi] = cx->pipeline(lib_mpp, std::string("ink_mpp_moe_gu_") + ctags[ci] + "_" + btags[bi]);
                    p_mpp_moe_dn_dir[ci][bi] = cx->pipeline(lib_mpp, std::string("ink_mpp_moe_dn_") + ctags[ci] + "_" + btags[bi]);
                }
            }
            p_mpp_moe_combine    = cx->pipeline(lib_mpp, "ink_mpp_moe_combine");
            p_mpp_prep_qr        = cx->pipeline(lib_mpp, "ink_mpp_prep_qr");
            p_mpp_relpos_gqa_pf  = cx->pipeline(lib_mpp, "ink_mpp_relpos_gqa_pf");

            const size_t mb_pad = (MB + 31ul) & ~31ul;
            const size_t max_tot_rows = MB * (size_t)c.top_k + (size_t)c.n_experts * 128ul;
            b_mpp_x_f16     = cx->alloc(std::max((size_t)8 * 9216, 3ul * MB * 4608ul) * sizeof(uint16_t));
            b_mpp_tmp_out   = cx->alloc(MB * (6552ul + 2112ul) * sizeof(float));
            b_mpp_qh        = cx->alloc(24ul * mb_pad * 128ul * sizeof(uint16_t));
            b_mpp_rh        = cx->alloc(24ul * mb_pad * 16ul * sizeof(uint16_t));
            b_mpp_srt_pair  = cx->alloc(max_tot_rows * sizeof(int32_t));
            b_mpp_pair_pos  = cx->alloc(MB * (size_t)c.top_k * sizeof(int32_t));
            b_mpp_tiles_128 = cx->alloc((max_tot_rows / 64ul + 256ul) * 16ul);
            b_mpp_tiles_64  = cx->alloc((max_tot_rows / 32ul + 256ul) * 16ul);
            b_mpp_tiles_32  = cx->alloc((max_tot_rows / 16ul + 256ul) * 16ul);
            b_mpp_tiles_16  = cx->alloc((max_tot_rows / 16ul + 256ul) * 16ul);
            b_mpp_meta      = cx->alloc(24ul * sizeof(uint32_t));
            b_mpp_xs        = cx->alloc(max_tot_rows * D * sizeof(uint16_t));
            b_mpp_hs        = cx->alloc(max_tot_rows * (size_t)c.inter * sizeof(uint16_t));
            b_mpp_ye        = cx->alloc(max_tot_rows * D * sizeof(float));

            const uint64_t ws = cx->recommended_working_set();
            mpp_decomp_cap = 0;
            use_mpp_trunk_f16 = (ws >= (24ull << 30));
            if (use_mpp_trunk_f16) {
                std::vector<mtl::Dispatch> init_ds;
                init_ds.reserve(512);
                auto cvt_tensor = [&](const InkTensorInfo& ti, const mtl::Arg& src_w, const mtl::Buffer& dst_b, size_t dst_row_off) {
                    const int N = (int)ti.rows(), K = (int)ti.cols();
                    const size_t byte_off = dst_row_off * (size_t)K * sizeof(uint16_t);
                    mtl::Dispatch d;
                    d.barrier = false;
                    if (ti.fmt == FMT_BF16) {
                        int tot = N * K;
                        d.p = &p_mpp_bf16_to_f16; d.grid[0] = (uint32_t)((tot + 1023) / 1024); d.tg[0] = 256;
                        d.args = {src_w, mtl::Arg::B(dst_b, byte_off), mtl::Arg::V(tot)};
                    } else if (ti.fmt == FMT_BF16X) {
                        // Same bf16 payload layout as FMT_BF16; widening through fp16 matches
                        // the widened-f32 source exactly (identical values in, identical rounding).
                        int tot = N * K;
                        d.p = &p_mpp_bf16_to_f16; d.grid[0] = (uint32_t)((tot + 1023) / 1024); d.tg[0] = 256;
                        d.args = {src_w, mtl::Arg::B(dst_b, byte_off), mtl::Arg::V(tot)};
                    } else if (ti.fmt == FMT_F32) {
                        int tot = N * K;
                        d.p = &p_mpp_f32_to_f16; d.grid[0] = (uint32_t)((tot + 1023) / 1024); d.tg[0] = 256;
                        d.args = {src_w, mtl::Arg::B(dst_b, byte_off), mtl::Arg::V(tot)};
                    } else if (ti.fmt == FMT_I4G64S) {
                        // int4 group-64 symmetric-zneg -> f16 staging: one thread per 64-col group.
                        const int ng64 = (int)(K / 64);
                        d.p = &p_mpp_i4_to_f16; d.grid[0] = (uint32_t)(N * ng64); d.tg[0] = 256;
                        d.args = {src_w, mtl::Arg::B(dst_b, byte_off), mtl::Arg::V(N), mtl::Arg::V(K)};
                    } else if (ti.fmt == FMT_Q8ROW) {
                        d.p = &p_mpp_q8_to_f16; d.grid[0] = (uint32_t)((K + 255) / 256); d.grid[1] = (uint32_t)N; d.tg[0] = 256;
                        d.args = {src_w, mtl::Arg::B(dst_b, byte_off), mtl::Arg::V(N), mtl::Arg::V(K)};
                    } else if (ti.fmt == FMT_SF4) {
                        d.p = &p_mpp_sf4_to_f16; d.grid[0] = (uint32_t)((K / 16 + 255) / 256); d.grid[1] = (uint32_t)N; d.tg[0] = 256;
                        d.args = {src_w, mtl::Arg::B(dst_b, byte_off), mtl::Arg::V(N), mtl::Arg::V(K)};
                    } else if (ti.fmt >= FMT_S2 && ti.fmt <= FMT_S8) {
                        int fmt_i = (int)ti.fmt;
                        d.p = &p_mpp_sk_to_f16; d.grid[0] = (uint32_t)((K + 255) / 256); d.grid[1] = (uint32_t)N; d.tg[0] = 32;
                        d.args = {src_w, mtl::Arg::B(dst_b, byte_off), mtl::Arg::V(N), mtl::Arg::V(K), mtl::Arg::V(fmt_i)};
                    }
                    init_ds.push_back(std::move(d));
                };
                auto cvt_trunk = [&](const std::string& name, const mtl::Buffer& dst_b, size_t dst_row_off) {
                    cvt_tensor(mod->man.get(name), mod->tw(name), dst_b, dst_row_off);
                };
                for (int il = 0; il < c.n_phys; ++il) {
                    std::string p = "model.llm.layers." + std::to_string(il);
                    const bool is_swa = (c.is_swa[il] != 0);
                    w_qrsg_f16[il] = cx->alloc(6552ul * D * sizeof(uint16_t));
                    cvt_trunk(p + ".attn.wq_du.weight",           w_qrsg_f16[il], 0);
                    cvt_trunk(p + ".attn.wr_du.weight",           w_qrsg_f16[il], 3072);
                    cvt_trunk(p + ".attn.attn_sink_proj.weight",  w_qrsg_f16[il], 3456);
                    cvt_trunk(p + ".attn.gate_attn.weight",       w_qrsg_f16[il], 3480);

                    const size_t krows = is_swa ? 1024ul : 1056ul;
                    w_k_f16[il] = cx->alloc(krows * D * sizeof(uint16_t));
                    w_v_f16[il] = cx->alloc(krows * D * sizeof(uint16_t));
                    cvt_trunk(p + ".attn.wk_dv.weight", w_k_f16[il], 0);
                    cvt_trunk(p + ".attn.wv_dv.weight", w_v_f16[il], 0);
                    if (!is_swa) {
                        cvt_trunk(p + ".attn.k_sconv.weight_proj", w_k_f16[il], 1024);
                        cvt_trunk(p + ".attn.v_sconv.weight_proj", w_v_f16[il], 1024);
                    }
                    w_wo_f16[il] = cx->alloc(D * 3072ul * sizeof(uint16_t));
                    cvt_trunk(p + ".attn.wo_ud.weight", w_wo_f16[il], 0);
                }
                const char* cnames[4] = {"attn", "k", "v", "mlp"};
                for (int il = c.core_start; il < c.core_end; ++il) {
                    std::string p = "model.llm.layers." + std::to_string(il);
                    const int ci = il - c.core_start;
                    for (int j = 0; j < 4; ++j) {
                        w_ctrl_dn_f16[ci][j] = cx->alloc((size_t)c.gate_rank * (2ul * D) * sizeof(uint16_t));
                        w_ctrl_gf_f16[ci][j] = cx->alloc((2ul * D) * (size_t)c.gate_rank * sizeof(uint16_t));
                        cvt_trunk(p + ".controllers." + cnames[j] + ".down_weight",   w_ctrl_dn_f16[ci][j], 0);
                        cvt_trunk(p + ".controllers." + cnames[j] + ".gain_weight",   w_ctrl_gf_f16[ci][j], 0);
                        cvt_trunk(p + ".controllers." + cnames[j] + ".forget_weight", w_ctrl_gf_f16[ci][j], D);
                    }
                }
                // Keep S5_K DSpark layers compressed (161 MB vs 496 MB FP16!) and run native LUT ink_linear_sk5_mm8 -> 3x less DRAM & -496 MiB RAM!
                use_dspark_f16 = false;
                if (use_dspark) {
                    const auto& gti = mod->man.get_d("dspark.layers.0.mlp.gate_proj.weight");
                    if (gti.fmt != FMT_S5) {
                        use_dspark_f16 = true;
                        auto cvt_dsp = [&](const std::string& name, mtl::Buffer& dst_b) {
                            const auto& ti = mod->man.get_d(name);
                            dst_b = cx->alloc((size_t)ti.rows() * (size_t)ti.cols() * sizeof(uint16_t));
                            cvt_tensor(ti, mod->dw(name), dst_b, 0);
                        };
                        for (int dl = 0; dl < 3; ++dl) {
                            std::string lp = "dspark.layers." + std::to_string(dl);
                            cvt_dsp(lp + ".self_attn.q_proj.weight", w_dsp_q_f16[dl]);
                            cvt_dsp(lp + ".self_attn.k_proj.weight", w_dsp_k_f16[dl]);
                            cvt_dsp(lp + ".self_attn.v_proj.weight", w_dsp_v_f16[dl]);
                            cvt_dsp(lp + ".self_attn.o_proj.weight", w_dsp_o_f16[dl]);
                            cvt_dsp(lp + ".mlp.gate_proj.weight",    w_dsp_g_f16[dl]);
                            cvt_dsp(lp + ".mlp.up_proj.weight",      w_dsp_u_f16[dl]);
                            cvt_dsp(lp + ".mlp.down_proj.weight",    w_dsp_d_f16[dl]);
                        }
                    }
                }
                tl_run_graph(init_ds);
            }
        }

        fprintf(stderr,
                "[ink_metal] runner ready: slots=%d ctx=%d batch=%d dspark=%d vision=%s mpp=%d(trunk=%d,hot=%d) kv=%s | KV=%.1f MiB SC=%.1f MiB TotalAlloc=%.2f GiB\n",
                max_slots, max_ctx, max_batch, (int)use_dspark,
                vis.loaded ? "loaded" : (pending_vision_path.empty() ? "off" : "lazy"),
                (int)use_mpp, (int)use_mpp_trunk_f16, mpp_decomp_cap,
                kv_fp8 ? "fp8" : "fp16", kv_bytes_tot / (1024.0 * 1024.0), sc_bytes_tot / (1024.0 * 1024.0),
                cx->allocated() / (1024.0 * 1024.0 * 1024.0));
        return true;
    }

    // INK_KV_DUMP support: write the first `npos` token positions of `slot`'s KV for the given
    // visits as raw row-major [npos, n_kv, head_dim] uint16 (FP16 bits) binaries + a JSON manifest.
    // Valid only right after a completed forward_batch (run_graph waits for the command buffer).
    // Ring caveat: positions are dumped by LINEAR index 0..npos-1, so the dump is meaningful for
    // sequences shorter than swa_ring (1024); beyond that the SWA rows are ring-wrapped.
    bool dump_kv_prefix(const std::string& dir, int slot, int npos,
                        const std::vector<int>& visits, std::string& err) {
        const auto& c = mod->man.c;
        if (slot < 0 || slot >= max_slots) { err = "dump_kv: slot out of range"; return false; }
        npos = std::min(npos, swa_ring);
        char cmd[1024];
        std::snprintf(cmd, sizeof cmd, "mkdir -p '%s'", dir.c_str());
        if (::system(cmd) != 0) { err = "dump_kv: mkdir failed"; return false; }
        std::string manifest;
        char mbuf[256];
        std::snprintf(mbuf, sizeof mbuf,
                      "{\"slot\":%d,\"npos\":%d,\"n_kv\":%d,\"head_dim\":%d,\"max_ctx\":%d,\"swa_ring\":%d,\"dtype\":\"fp16-bits\",\"fp8_cache\":%d,\"layout\":\"row-major [pos][head][dim]\",\"visits\":[",
                      slot, npos, c.n_kv, c.head_dim, max_ctx, swa_ring, kv_fp8);
        manifest = mbuf;
        bool first = true;
        for (int v : visits) {
            if (v < 0 || v >= c.n_visits) continue;
            const int stride = visit_kv_stride[v];
            const int take = std::min(npos, stride);
            const size_t row_bytes = (size_t)c.n_kv * c.head_dim * sizeof(uint16_t);
            std::vector<uint16_t> rowbuf((size_t)c.n_kv * c.head_dim);
            for (int kORv = 0; kORv < 2; ++kORv) {
                const mtl::Buffer& buf = kORv == 0 ? kv_k[v] : kv_v[v];
                const float kv_scale = (kORv == 0) ? kFp8KvKScale : kFp8KvVScale;
                const uint8_t* base8 = buf.as<uint8_t>() + (size_t)slot * stride * c.n_kv * c.head_dim;
                char path[1024];
                std::snprintf(path, sizeof path, "%s/kv_v%02d_%s.bin", dir.c_str(), v, kORv == 0 ? "k" : "v");
                FILE* f = std::fopen(path, "wb");
                if (!f) { err = std::string("dump_kv: cannot open ") + path; return false; }
                for (int p = 0; p < take; ++p) {
                    const uint8_t* row = base8 + (size_t)p * c.n_kv * c.head_dim * (kv_fp8 ? 1 : 2);
                    if (kv_fp8) {
                        // decode fp8 -> fp16 bits so the dump dtype stays "fp16-bits" regardless of cache dtype
                        for (size_t i = 0; i < rowbuf.size(); ++i)
                            rowbuf[i] = ink2::f32_to_fp16(ink2::fp8_e4m3_to_f32(row[i]) * kv_scale);
                        std::fwrite(rowbuf.data(), 1, row_bytes, f);
                    } else {
                        std::fwrite(row, 1, row_bytes, f);
                    }
                }
                std::fclose(f);
            }
            const int ip = c.phys_for_visit(v);
            std::snprintf(mbuf, sizeof mbuf, "%s{\"visit\":%d,\"phys\":%d,\"swa\":%d,\"stride\":%d}",
                          first ? "" : ",", v, ip, c.is_swa[ip] ? 1 : 0, stride);
            manifest += mbuf;
            first = false;
        }
        manifest += "]}";
        char mpath[1024];
        std::snprintf(mpath, sizeof mpath, "%s/manifest.json", dir.c_str());
        FILE* f = std::fopen(mpath, "wb");
        if (!f) { err = "dump_kv: cannot open manifest"; return false; }
        std::fwrite(manifest.data(), 1, manifest.size(), f);
        std::fclose(f);
        std::fprintf(stderr, "[ink_metal] INK_KV_DUMP: %d visits x %d positions of slot %d -> %s\n",
                     (int)visits.size(), npos, slot, dir.c_str());
        return true;
    }

    bool ensure_vision(std::string& err) {
        if (vis.loaded) return true;
        if (pending_vision_path.empty()) {
            err = "metal vision path not configured";
            return false;
        }
        return vis.load(*cx, lib_codecs, lib_vis, pending_vision_path, &InkMetalModel::read_section0_json, err);
    }

    // Reset ShortConv state for a slot (called before starting a fresh sequence in slot `s`)
    void reset_slot(int s) {
        if (s < 0 || s >= max_slots || !mod || sc_hist_k.empty()) return;
        const auto& c = mod->man.c;
        const size_t sc_kv = 3ul * (c.n_kv * c.head_dim) * sizeof(float);
        const size_t sc_d  = 3ul * c.hidden * sizeof(float);
        for (int v = 0; v < c.n_visits; ++v) {
            std::memset(sc_hist_k[v].as<uint8_t>() + (size_t)s * sc_kv, 0, sc_kv);
            std::memset(sc_hist_v[v].as<uint8_t>() + (size_t)s * sc_kv, 0, sc_kv);
            std::memset(sc_hist_attn[v].as<uint8_t>() + (size_t)s * sc_d, 0, sc_d);
            std::memset(sc_hist_mlp[v].as<uint8_t>() + (size_t)s * sc_d, 0, sc_d);
        }
        // A fresh sequence re-prefills from scratch: the fold must fire again at the new
        // prefill->decode boundary.
        if ((int)lb_seen_prefill.size() > s) lb_seen_prefill[s] = 0;
        if ((int)lb_folded.size() > s) lb_folded[s] = 0;
        if ((int)pkv_seen_prefill.size() > s) pkv_seen_prefill[s] = 0;
        if ((int)pkv_replicated.size() > s) pkv_replicated[s] = 0;
    }

    // LoopBridge one-shot fold emit (Cut-1). Pushed at the head of the first decode-phase
    // step's dispatch stream for the slot; the math contract is fold_ref.py exactly:
    //   - in-loop globals (phys L11/L17 -> off 0/1): pass-k rows of the prompt range become
    //     in[j(k)] + sum_p in[p] @ delta[k][off][p], tail pairing j(k) = k+1 (m=3, n=2);
    //     row-local in-place, inputs staged in threadgroup memory before writes.
    //   - post-loop global (phys L23): shared KV remapped in place with k_post[0]/v_post[0].
    //   - SWA loop layers + ALL loop-core ShortConv histories: plain copy pass-1 -> pass-0,
    //     then pass-2 -> pass-1 (never clobbering a not-yet-read source, since dst < src).
    // Prelude/coda states are pass-independent and untouched.
    // fold_rows = number of prefilled positions for this slot (= pos of the triggering
    // step's first token of the slot).
    void emit_loopbridge_fold(std::vector<mtl::Dispatch>& ds, int slot, int fold_rows) {
        const auto& c = mod->man.c;
        const int clen = c.core_end - c.core_start;
        const int nkv_hd = c.n_kv * c.head_dim;   // 1024 elements per KV row
        const int rows_per_tg = 8;
        const uint32_t gx = (uint32_t)((fold_rows + rows_per_tg - 1) / rows_per_tg);

        auto slice_off = [&](const mtl::Buffer& buf, int stride_rows, int elem_bytes) -> size_t {
            return (size_t)slot * (size_t)stride_rows * (size_t)nkv_hd * (size_t)elem_bytes;
        };
        // SWA KV slot slices are contiguous [stride, n_kv*head_dim] fp16.
        auto push_copy_bytes = [&](const mtl::Buffer& src, size_t soff, const mtl::Buffer& dst, size_t doff, size_t nbytes) {
            mtl::Dispatch d;
            d.p = &p_copy_f32;
            const int n_floats = (int)(nbytes / 4);
            d.grid[0] = (uint32_t)((n_floats + 255) / 256);
            d.tg[0] = 256;
            d.args = {mtl::Arg::B(src, soff), mtl::Arg::B(dst, doff), mtl::Arg::V(n_floats)};
            ds.push_back(std::move(d));
        };

        int g_idx = 0;   // running index over in-loop global layers (0 = L11, 1 = L17)
        for (int li = 0; li < clen; ++li) {
            const int ip = c.core_start + li;
            const int v0 = c.core_start + li;             // pass-0 visit
            const int v1 = v0 + clen;                     // pass-1 visit
            const int v2 = v1 + clen;                     // pass-2 visit
            if (!c.is_swa[ip]) {
                // Global in-loop layer: cross-pass linear fold for K and V.
                const int stride = visit_kv_stride[v0];
                const size_t so0 = slice_off(kv_k[v0], stride, 2);
                const size_t so1 = slice_off(kv_k[v1], stride, 2);
                const size_t so2 = slice_off(kv_k[v2], stride, 2);
                const size_t vo0 = slice_off(kv_v[v0], stride, 2);
                const size_t vo1 = slice_off(kv_v[v1], stride, 2);
                const size_t vo2 = slice_off(kv_v[v2], stride, 2);
                mtl::Dispatch d;
                d.p = &p_kfold_loop;
                d.grid[0] = gx; d.grid[1] = (uint32_t)c.n_kv;
                d.tg[0] = 128;
                d.tg_mem = (uint32_t)(2 * 3 * 128 * sizeof(float));
                int rt = fold_rows;
                int rpt = rows_per_tg;
                int oi = g_idx;
                d.args = {mtl::Arg::B(kv_k[v0], so0), mtl::Arg::B(kv_k[v1], so1), mtl::Arg::B(kv_k[v2], so2),
                          mtl::Arg::B(kv_v[v0], vo0), mtl::Arg::B(kv_v[v1], vo1), mtl::Arg::B(kv_v[v2], vo2),
                          mtl::Arg::B(b_lb_kloop), mtl::Arg::B(b_lb_vloop),
                          mtl::Arg::V(rt), mtl::Arg::V(rpt), mtl::Arg::V(oi)};
                ds.push_back(std::move(d));
                ++g_idx;
            } else {
                // SWA loop layer: tail-pairing copy of the ring rows.
                const int stride = visit_kv_stride[v0];   // swa_ring
                const size_t ring_bytes = (size_t)stride * (size_t)nkv_hd * 2;
                const size_t o0 = slice_off(kv_k[v0], stride, 2);
                const size_t o1 = slice_off(kv_k[v1], stride, 2);
                const size_t o2 = slice_off(kv_k[v2], stride, 2);
                push_copy_bytes(kv_k[v1], o1, kv_k[v0], o0, ring_bytes);
                push_copy_bytes(kv_k[v2], o2, kv_k[v1], o1, ring_bytes);
                const size_t u0 = slice_off(kv_v[v0], stride, 2);
                const size_t u1 = slice_off(kv_v[v1], stride, 2);
                const size_t u2 = slice_off(kv_v[v2], stride, 2);
                push_copy_bytes(kv_v[v1], u1, kv_v[v0], u0, ring_bytes);
                push_copy_bytes(kv_v[v2], u2, kv_v[v1], u1, ring_bytes);
            }
            // ShortConv 3-lag history of every loop-core visit: tail-pairing copy.
            const size_t sc_kv_floats = 3ull * (size_t)nkv_hd;
            const size_t sc_d_floats  = 3ull * (size_t)c.hidden;
            const size_t sc_kv_bytes = sc_kv_floats * 4;
            const size_t sc_d_bytes  = sc_d_floats * 4;
            push_copy_bytes(sc_hist_k[v1], (size_t)slot * sc_kv_bytes, sc_hist_k[v0], (size_t)slot * sc_kv_bytes, sc_kv_bytes);
            push_copy_bytes(sc_hist_k[v2], (size_t)slot * sc_kv_bytes, sc_hist_k[v1], (size_t)slot * sc_kv_bytes, sc_kv_bytes);
            push_copy_bytes(sc_hist_v[v1], (size_t)slot * sc_kv_bytes, sc_hist_v[v0], (size_t)slot * sc_kv_bytes, sc_kv_bytes);
            push_copy_bytes(sc_hist_v[v2], (size_t)slot * sc_kv_bytes, sc_hist_v[v1], (size_t)slot * sc_kv_bytes, sc_kv_bytes);
            push_copy_bytes(sc_hist_attn[v1], (size_t)slot * sc_d_bytes, sc_hist_attn[v0], (size_t)slot * sc_d_bytes, sc_d_bytes);
            push_copy_bytes(sc_hist_attn[v2], (size_t)slot * sc_d_bytes, sc_hist_attn[v1], (size_t)slot * sc_d_bytes, sc_d_bytes);
            push_copy_bytes(sc_hist_mlp[v1], (size_t)slot * sc_d_bytes, sc_hist_mlp[v0], (size_t)slot * sc_d_bytes, sc_d_bytes);
            push_copy_bytes(sc_hist_mlp[v2], (size_t)slot * sc_d_bytes, sc_hist_mlp[v1], (size_t)slot * sc_d_bytes, sc_d_bytes);
        }

        // Post-loop coda globals (phys L23 for this model): one shared KV copy, in-place remap.
        for (int ip = c.core_end; ip < c.n_phys; ++ip) {
            if (c.is_swa[ip]) continue;
            const int v = c.core_start + clen * c.alloc_passes + (ip - c.core_end);
            const int stride = visit_kv_stride[v];
            const size_t so0 = slice_off(kv_k[v], stride, 2);
            const size_t vo0 = slice_off(kv_v[v], stride, 2);
            mtl::Dispatch d;
            d.p = &p_kfold_post;
            d.grid[0] = gx; d.grid[1] = (uint32_t)c.n_kv;
            d.tg[0] = 128;
            d.tg_mem = (uint32_t)(2 * 128 * sizeof(float));
            int rt = fold_rows;
            int rpt = rows_per_tg;
            d.args = {mtl::Arg::B(kv_k[v], so0), mtl::Arg::B(kv_v[v], vo0),
                      mtl::Arg::B(b_lb_kpost), mtl::Arg::B(b_lb_vpost),
                      mtl::Arg::V(rt), mtl::Arg::V(rpt)};
            ds.push_back(std::move(d));
        }
        std::fprintf(stderr, "[ink loopbridge] fold emitted: slot=%d rows=%d (in-loop globals=%d, one-shot)\n",
                     slot, fold_rows, g_idx);
    }

    // INK_PREFILL_KV_MODE=memcpy replication emit (yoco-prefill P1). Pushed at the head of
    // the first decode-phase step's dispatch stream for the slot, mirroring the LoopBridge
    // fold's one-shot boundary semantics. Unlike the fold this is a pure BYTE copy:
    //   - source: pass (src_pass) = the LAST EXECUTED prefill pass (INK_PREFILL_PASSES - 1);
    //   - targets: every pass slot in (src_pass, alloc_passes);
    //   - all 12 loop-core layers (SWA and global alike): KV rows [0, rows) of the slot
    //     slice. SWA ring positions are positional modulo-stride, so rows [0, rows) cover
    //     the full live ring content for every position < rows even after wrap; copying the
    //     ring verbatim preserves the ring layout bit-for-bit (no modulo surgery needed).
    //   - loop-core ShortConv 3-lag histories (k/v/attn/mlp) per visit: same pass-to-pass
    //     copy — the k=4 conv tail-window fix the design document calls cheap repair.
    // Rows beyond `rows` are decode territory: written natively per pass at decode time,
    // so they are never replicated. Stale bytes outside the written range are unreachable
    // reads (attention/conv are position-bounded), so copying only [0, rows) is sufficient.
    // fp16/fp8 agnostic: everything is byte-counted copies via p_copy_f32 (sizes are
    // multiples of 4 in both dtypes: stride/ring are 64-aligned, n_kv*head_dim = 1024).
    void emit_prefill_kv_replicate(std::vector<mtl::Dispatch>& ds, int slot, int rows, int src_pass) {
        const auto& c = mod->man.c;
        const int clen = c.core_end - c.core_start;
        const int nkv_hd = c.n_kv * c.head_dim;   // 1024 elements per KV row
        const int elem_b = kv_fp8 ? 1 : 2;

        auto push_copy_bytes = [&](const mtl::Buffer& src, size_t soff, const mtl::Buffer& dst, size_t doff, size_t nbytes) {
            mtl::Dispatch d;
            d.p = &p_copy_f32;
            const int n_floats = (int)(nbytes / 4);
            d.grid[0] = (uint32_t)((n_floats + 255) / 256);
            d.tg[0] = 256;
            d.args = {mtl::Arg::B(src, soff), mtl::Arg::B(dst, doff), mtl::Arg::V(n_floats)};
            ds.push_back(std::move(d));
        };

        for (int li = 0; li < clen; ++li) {
            const int vsrc = c.core_start + src_pass * clen + li;
            const int stride = visit_kv_stride[vsrc];
            // KV rows to copy: min(rows, stride) — SWA ring content wraps modulo the ring,
            // so live rows never exceed the ring width even for very long prompts.
            const int copy_rows = std::min(rows, stride);
            const size_t kv_bytes = (size_t)copy_rows * (size_t)nkv_hd * (size_t)elem_b;
            const size_t slice = (size_t)stride * (size_t)nkv_hd * (size_t)elem_b;
            for (int tgt = src_pass + 1; tgt < c.alloc_passes; ++tgt) {
                const int vtgt = c.core_start + tgt * clen + li;
                push_copy_bytes(kv_k[vsrc], (size_t)slot * slice, kv_k[vtgt], (size_t)slot * slice, kv_bytes);
                push_copy_bytes(kv_v[vsrc], (size_t)slot * slice, kv_v[vtgt], (size_t)slot * slice, kv_bytes);
            }
        }
        // ShortConv state slices are stride-independent: [slot, 3*width] fp32 per visit.
        const size_t sc_kv_bytes = 3ull * (size_t)nkv_hd * 4;
        const size_t sc_d_bytes  = 3ull * (size_t)c.hidden * 4;
        for (int li = 0; li < clen; ++li) {
            const int vsrc = c.core_start + src_pass * clen + li;
            for (int tgt = src_pass + 1; tgt < c.alloc_passes; ++tgt) {
                const int vtgt = c.core_start + tgt * clen + li;
                push_copy_bytes(sc_hist_k[vsrc], (size_t)slot * sc_kv_bytes, sc_hist_k[vtgt], (size_t)slot * sc_kv_bytes, sc_kv_bytes);
                push_copy_bytes(sc_hist_v[vsrc], (size_t)slot * sc_kv_bytes, sc_hist_v[vtgt], (size_t)slot * sc_kv_bytes, sc_kv_bytes);
                push_copy_bytes(sc_hist_attn[vsrc], (size_t)slot * sc_d_bytes, sc_hist_attn[vtgt], (size_t)slot * sc_d_bytes, sc_d_bytes);
                push_copy_bytes(sc_hist_mlp[vsrc], (size_t)slot * sc_d_bytes, sc_hist_mlp[vtgt], (size_t)slot * sc_d_bytes, sc_d_bytes);
            }
        }
        std::fprintf(stderr, "[ink PREFILL-KV] replicate emitted: slot=%d rows=%d src_pass=%d (memcpy arm, one-shot)\n",
                     slot, rows, src_pass);
    }

    // ---- Cut-2 emit helpers (decode steps only; callers gate on pure_prefill_step) ----
    // Pre-attention projection LoRA (q/k/v/o.gate/rel) for one layer visit: stage A computes
    // z = A @ x for all 5 families in one dispatch, stage B accumulates B @ z onto the raw
    // projection outputs. x rows are contiguous fp32 (stride 2304) inside their b_in3 segment.
    void emit_lb_attn_lora(std::vector<mtl::Dispatch>& ds, int ip, int M,
                           const mtl::Arg& in_q, const mtl::Arg& in_k, const mtl::Arg& in_v) {
        const size_t aoff = (size_t)(ip - 6) * kLbWpreAFloats * 4;
        const size_t boff = (size_t)(ip - 6) * kLbWpreBFloats * 4;
        int xs = 2304;
        {
            mtl::Dispatch d;
            d.p = &p_lb_pre_a;
            d.grid[0] = (528 + 7) / 8; d.grid[1] = (uint32_t)M; d.tg[0] = 256;
            d.args = {in_q, in_k, in_v, mtl::Arg::B(b_lb_wpre_a, aoff), mtl::Arg::B(b_lb_z), mtl::Arg::V(xs)};
            ds.push_back(std::move(d));
        }
        {
            mtl::Dispatch d;
            d.p = &p_lb_pre_b;
            d.grid[0] = (8576 + 7) / 8; d.grid[1] = (uint32_t)M; d.tg[0] = 256;
            d.args = {mtl::Arg::B(b_lb_z), mtl::Arg::B(b_lb_wpre_b, boff),
                      mtl::Arg::B(b_q), mtl::Arg::B(b_k_raw), mtl::Arg::B(b_v_raw),
                      mtl::Arg::B(b_gate_attn), mtl::Arg::B(b_r)};
            ds.push_back(std::move(d));
        }
    }

    // o.linear LoRA: input is the GATED attention output b_attn_out [M, 3072], output
    // accumulates onto b_wo_raw [M, 2304]. z rows 0..127 of the shared scratch.
    void emit_lb_olin_lora(std::vector<mtl::Dispatch>& ds, int ip, int M) {
        const size_t aoff = (size_t)(ip - 6) * kLbWolinAFloats * 4;
        const size_t boff = (size_t)(ip - 6) * kLbWolinBFloats * 4;
        {
            int K = 3072, nrows = 128, xs = 3072, accum = 0, zs = 768;
            mtl::Dispatch d;
            d.p = &p_lb_gemv_a;
            d.grid[0] = (128 + 7) / 8; d.grid[1] = (uint32_t)M; d.tg[0] = 256;
            d.args = {mtl::Arg::B(b_attn_out), mtl::Arg::B(b_lb_wolin_a, aoff), mtl::Arg::B(b_lb_z),
                      mtl::Arg::V(K), mtl::Arg::V(nrows), mtl::Arg::V(xs), mtl::Arg::V(accum), mtl::Arg::V(zs)};
            ds.push_back(std::move(d));
        }
        {
            int K = 128, nrows = 2304, xs = 768, accum = 1, zs = 2304;
            mtl::Dispatch d;
            d.p = &p_lb_gemv_a;
            d.grid[0] = (2304 + 7) / 8; d.grid[1] = (uint32_t)M; d.tg[0] = 256;
            d.args = {mtl::Arg::B(b_lb_z), mtl::Arg::B(b_lb_wolin_b, boff), mtl::Arg::B(b_wo_raw),
                      mtl::Arg::V(K), mtl::Arg::V(nrows), mtl::Arg::V(xs), mtl::Arg::V(accum), mtl::Arg::V(zs)};
            ds.push_back(std::move(d));
        }
    }

    // Router delta: logits += mlp_in @ ΔW (ToggleRouterDelta; the +bias/topk downstream
    // read the updated logits unchanged).
    void emit_lb_router_delta(std::vector<mtl::Dispatch>& ds, int ip, int M) {
        const size_t woff = (size_t)(ip - 6) * kLbRouterFloats * 4;
        int K = 2304, nrows = 128, xs = 2304, accum = 1, zs = 128;
        mtl::Dispatch d;
        d.p = &p_lb_gemv_a;
        d.grid[0] = (128 + 7) / 8; d.grid[1] = (uint32_t)M; d.tg[0] = 256;
        d.args = {mtl::Arg::B(b_mlp_in), mtl::Arg::B(b_lb_router, woff), mtl::Arg::B(b_r_logits),
                  mtl::Arg::V(K), mtl::Arg::V(nrows), mtl::Arg::V(xs), mtl::Arg::V(accum), mtl::Arg::V(zs)};
        ds.push_back(std::move(d));
    }

    // Message-gate down_proj LoRA: correct b_ctrl_gate rows in place for gates [g0, g0+ngates).
    // x strides: cat rows at g*M*4608 + m*4608; gate rows at g*M*64 + m*64. Must be pushed
    // after the down_proj outputs are complete and before any gain/forget consumer.
    void emit_lb_gate_delta(std::vector<mtl::Dispatch>& ds, int ip, int M, int g0, int ngates) {
        const size_t aoff = (size_t)(ip - 6) * kLbGateAFloats * 4 + (size_t)g0 * 16 * 4608 * 4;
        const size_t boff = (size_t)(ip - 6) * kLbGateBFloats * 4 + (size_t)g0 * 64 * 16 * 4;
        int xm = 2 * 2304, xg = M * 2 * 2304, om = 64, og = M * 64, ng = ngates;
        mtl::Dispatch d;
        d.p = &p_lb_gate_delta;
        d.grid[0] = (uint32_t)ngates; d.grid[1] = (uint32_t)M; d.tg[0] = 256;
        d.tg_mem = 64;
        d.args = {mtl::Arg::B(b_cat), mtl::Arg::B(b_lb_gate_a, aoff), mtl::Arg::B(b_lb_gate_b, boff),
                  mtl::Arg::B(b_ctrl_gate),
                  mtl::Arg::V(xm), mtl::Arg::V(xg), mtl::Arg::V(om), mtl::Arg::V(og), mtl::Arg::V(ng)};
        ds.push_back(std::move(d));
    }

    // Snapshot / restore ShortConv states for a slot (needed for lossless speculative rollback!)
    struct SlotSconvSnap {
        std::vector<float> k, v, attn, mlp;
    };
    void snapshot_slot(int s, SlotSconvSnap& snap) const {
        if (s < 0 || s >= max_slots || !mod || sc_hist_k.empty()) return;
        const auto& c = mod->man.c;
        const size_t nkv = 3ul * (c.n_kv * c.head_dim);
        const size_t nd  = 3ul * c.hidden;
        snap.k.resize(c.n_visits * nkv);
        snap.v.resize(c.n_visits * nkv);
        snap.attn.resize(c.n_visits * nd);
        snap.mlp.resize(c.n_visits * nd);
        for (int v = 0; v < c.n_visits; ++v) {
            std::memcpy(snap.k.data() + v * nkv, sc_hist_k[v].as<float>() + s * nkv, nkv * 4);
            std::memcpy(snap.v.data() + v * nkv, sc_hist_v[v].as<float>() + s * nkv, nkv * 4);
            std::memcpy(snap.attn.data() + v * nd, sc_hist_attn[v].as<float>() + s * nd, nd * 4);
            std::memcpy(snap.mlp.data() + v * nd, sc_hist_mlp[v].as<float>() + s * nd, nd * 4);
        }
    }
    void restore_slot(int s, const SlotSconvSnap& snap) {
        if (s < 0 || s >= max_slots || !mod || sc_hist_k.empty()) return;
        const auto& c = mod->man.c;
        const size_t nkv = 3ul * (c.n_kv * c.head_dim);
        const size_t nd  = 3ul * c.hidden;
        for (int v = 0; v < c.n_visits; ++v) {
            std::memcpy(sc_hist_k[v].as<float>() + s * nkv, snap.k.data() + v * nkv, nkv * 4);
            std::memcpy(sc_hist_v[v].as<float>() + s * nkv, snap.v.data() + v * nkv, nkv * 4);
            std::memcpy(sc_hist_attn[v].as<float>() + s * nd, snap.attn.data() + v * nd, nd * 4);
            std::memcpy(sc_hist_mlp[v].as<float>() + s * nd, snap.mlp.data() + v * nd, nd * 4);
        }
    }

    // O(1) ZERO-REPLAY speculative rollback: restores exact post-row-`step_idx` ShortConv & f_rnn state!
    // step_idx is the BATCH ROW of the last committed input token, in whichever index space
    // the caller's verify batch used — both call families agree on the value because the
    // ring rows are global-batch-row indexed and single-slot fused batches start at row 0:
    //   - serve ring-hit path: step_idx = m_star, the global batch row whose pos == keep_len-1;
    //   - fused/legacy single-slot paths: step_idx = acc (accepted drafts), since row 0 is the
    //     anchor input and row i carries draft_ids[i-1], so row acc is exactly the input row
    //     of the last committed token (apos-1 semantics, same as vendor hidden_states[ends-1]).
    void restore_verify_step(int s, int step_idx) {
        if (step_idx < 0 || step_idx >= 32) return;
        const auto& c = mod->man.c;
        const size_t nkv = 3ul * (c.n_kv * c.head_dim);
        const size_t nd  = 3ul * c.hidden;
        for (int v = 0; v < c.n_visits; ++v) {
            std::memcpy(sc_hist_k[v].as<float>() + (size_t)s * nkv, sc_ring_k[v].as<float>() + (size_t)step_idx * nkv, nkv * 4);
            std::memcpy(sc_hist_v[v].as<float>() + (size_t)s * nkv, sc_ring_v[v].as<float>() + (size_t)step_idx * nkv, nkv * 4);
            std::memcpy(sc_hist_attn[v].as<float>() + (size_t)s * nd, sc_ring_attn[v].as<float>() + (size_t)step_idx * nd, nd * 4);
            std::memcpy(sc_hist_mlp[v].as<float>() + (size_t)s * nd, sc_ring_mlp[v].as<float>() + (size_t)step_idx * nd, nd * 4);
        }
        if (use_dspark) {
            const size_t D = (size_t)c.hidden;
            std::memcpy(dsp_frnn_slot.as<float>() + (size_t)s * D, dsp_frnn_tmp.as<float>() + (size_t)step_idx * D, D * 4);
        }
    }

    // Helper: push linear dispatch (auto-dispatches BF16/Q8_ROW/F32/S_K across mv1, mm8, and mm32x64!)
    void push_linear(std::vector<mtl::Dispatch>& ds, const InkTensorInfo& ti, const mtl::Arg& w_arg,
                     const mtl::Arg& x_arg, const mtl::Arg& y_arg, int N, int K, int M,
                     bool barrier = true, bool exact_f32 = false) {
        mtl::Dispatch d;
        d.barrier = barrier;
        if (ti.fmt == FMT_BF16) {
            if (M == 1) {
                d.p = &p_lin_bf16_mv1;
                d.grid[0] = (uint32_t)((N + 31) / 32);
                d.tg[0] = 256;
            } else if (M >= 2 && M <= 8 && N >= 32768) {
                // On huge vocab unembed (N=200k), simdgroup_half8x8 mm8 beats register mv at M=2..8 (cuts DSpark k=2..4 by -0.7 ms!)
                d.p = &p_lin_bf16_mm8;
                d.grid[0] = (uint32_t)((N + 63) / 64);
                d.tg[0] = 256;
            } else if (M <= 8) {
                // Single-pass barrier-free register GEMV (exact FP32 activations, ~1.8x faster than mm8 at M=2..4!)
                d.p = &p_lin_bf16_mv;
                d.grid[0] = (uint32_t)((N + 15) / 16);
                d.tg[0] = 256;
            } else {
                d.p = &p_lin_bf16_mm;
                d.grid[0] = (uint32_t)((N + 63) / 64);
                d.grid[1] = (uint32_t)((M + 63) / 64);
                d.tg[0] = 256;
            }
        } else if (ti.fmt == FMT_Q8ROW) {
            if (M == 1 && (K & 15) == 0) {
                static const bool q8wide = std::getenv("INK_Q8WIDE") != nullptr;
                d.p = q8wide ? &p_lin_q8_mv1_wide : &p_lin_q8_mv1;
                d.grid[0] = (uint32_t)((N + 31) / 32);
                d.tg[0] = 256;
            } else if (M >= 2 && M <= 8 && N >= 32768) {
                d.p = &p_lin_q8_mm8;
                d.grid[0] = (uint32_t)((N + 63) / 64);
                d.tg[0] = 256;
            } else if (M <= 8) {
                // Single-pass barrier-free 1B-weight register GEMV (2x less DRAM than FP16 MPP, exact FP32 activations!)
                d.p = &p_lin_q8_mv;
                d.grid[0] = (uint32_t)((N + 15) / 16);
                d.tg[0] = 256;
            } else {
                d.p = &p_lin_q8_mm;
                d.grid[0] = (uint32_t)((N + 63) / 64);
                d.grid[1] = (uint32_t)((M + 31) / 32);
                d.tg[0] = 256;
            }
        } else if (ti.fmt == FMT_I4G64S) {
            // int4 group-64 symmetric-zneg: GEMV tiering mirrors Q8 (mv1 / mv); no GEMM in v1
            // per design/i4g64a-metal-kernel-spec.md — M>8 falls to the mv kernel (correct, slower).
            if (M == 1 && (K & 63) == 0) {
                static const bool i4xq8 = std::getenv("INK_I4XQ8") != nullptr;
                d.p = i4xq8 ? &p_lin_i4_mv1_xq8 : &p_lin_i4_mv1;
                d.grid[0] = (uint32_t)((N + 31) / 32);
                d.tg[0] = 256;
            } else {
                d.p = &p_lin_i4_mv;
                d.grid[0] = (uint32_t)((N + 15) / 16);
                d.tg[0] = 256;
            }
        } else if (ti.fmt == FMT_F32) {
            if (M > 8 && !exact_f32) {
                d.p = &p_lin_f32_mm;
                d.grid[0] = (uint32_t)((N + 63) / 64);
                d.grid[1] = (uint32_t)((M + 31) / 32);
                d.tg[0] = 256;
            } else if (M >= 64 && exact_f32) {
                d.p = &p_lin_f32_exact_mm;
                d.grid[0] = (uint32_t)((N + 31) / 32);
                d.grid[1] = (uint32_t)((M + 31) / 32);
                d.tg[0] = 128;
            } else {
                d.p = &p_lin_f32;
                d.grid[0] = (uint32_t)((N + 3) / 4);
                d.grid[1] = (uint32_t)((M + 3) / 4);
                d.tg[0] = 128;
            }
        } else if (ti.fmt == FMT_BF16X) {
            // Exact-order BF16W kernels: bit-identical clones of the F32 kernels above
            // (widening is lossless, lane assignment & reduction order unchanged).
            // Kernel selection mirrors the FMT_F32 branch exactly.
            if (M > 8 && !exact_f32) {
                d.p = &p_lin_bf16w_mm;
                d.grid[0] = (uint32_t)((N + 63) / 64);
                d.grid[1] = (uint32_t)((M + 31) / 32);
                d.tg[0] = 256;
            } else if (M >= 64 && exact_f32) {
                d.p = &p_lin_bf16w_exact_mm;
                d.grid[0] = (uint32_t)((N + 31) / 32);
                d.grid[1] = (uint32_t)((M + 31) / 32);
                d.tg[0] = 128;
            } else {
                d.p = &p_lin_bf16w;
                d.grid[0] = (uint32_t)((N + 3) / 4);
                d.grid[1] = (uint32_t)((M + 3) / 4);
                d.tg[0] = 128;
            }
        } else if (ti.fmt >= FMT_S2 && ti.fmt <= FMT_S8) {
            if (ti.fmt == FMT_S6 && M >= 2 && M <= 8 && is_apple10) {
                d.p = &p_lin_sk6_mm8;
                d.grid[0] = (uint32_t)((N + 63) / 64);
                d.tg[0] = 256;
            } else if (ti.fmt == FMT_S5 && M >= 2 && M <= 8) {
                d.p = &p_lin_sk5_mm8;
                d.grid[0] = (uint32_t)((N + 63) / 64);
                d.tg[0] = 256;
            } else {
                d.p = &p_lin_sk[ti.fmt];
                d.grid[0] = (uint32_t)((N + 15) / 16);
                d.tg[0] = 256;
            }
        } else if (ti.fmt == FMT_SF4) {
            // NVFP4 dense linear: E2M1 codes + E4M3 block-16 scales. Register GEMV,
            // one 16-weight block per lane iter (8B codes + 1B scale per row).
            // INK_SF4_TGLUT=1 selects the threadgroup-SRAM fp4-pair LUT variants;
            // dispatch shape and kernel arguments are unchanged.
            static const bool sf4_tglut = std::getenv("INK_SF4_TGLUT") != nullptr;
            if (sf4_tglut && !p_lin_sf4_tglut_mv1.handle) {
                p_lin_sf4_tglut_mv1 = cx->pipeline(lib_codecs, "ink_linear_sf4_tglut_mv1");
                p_lin_sf4_tglut_mv  = cx->pipeline(lib_codecs, "ink_linear_sf4_tglut_mv");
                fprintf(stderr, "[ink_metal] INK_SF4_TGLUT=1: threadgroup-SRAM fp4-pair LUT sf4 GEMV variant active\n");
            }
            if (M == 1 && (K & 15) == 0) {
                d.p = sf4_tglut ? &p_lin_sf4_tglut_mv1 : &p_lin_sf4_mv1;
                d.grid[0] = (uint32_t)((N + 31) / 32);
                d.tg[0] = 256;
            } else if ((K & 15) == 0) {
                d.p = sf4_tglut ? &p_lin_sf4_tglut_mv : &p_lin_sf4_mv;
                d.grid[0] = (uint32_t)((N + 15) / 16);
                d.tg[0] = 256;
            } else {
                fprintf(stderr, "[ink_metal] SF4 linear requires K %% 16 == 0 for %s (K=%d)\n", ti.name.c_str(), K);
                exit(2);
            }
        } else {
            fprintf(stderr, "[ink_metal] unsupported linear fmt %d for %s\n", ti.fmt, ti.name.c_str());
            exit(2);
        }
        d.args = {w_arg, x_arg, y_arg, mtl::Arg::V(N), mtl::Arg::V(K), mtl::Arg::V(M)};
        ds.push_back(std::move(d));
    }

    void push_trunk_linear(std::vector<mtl::Dispatch>& ds, const std::string& name,
                           const mtl::Arg& x_arg, const mtl::Arg& y_arg, int M, int N_override = -1,
                           bool barrier = true, bool exact_f32 = false) {
        const auto& ti = mod->man.get(name);
        const int N = N_override > 0 ? N_override : (int)ti.rows();
        const int K = (int)ti.cols();
        push_linear(ds, ti, mod->tw(name), x_arg, y_arg, N, K, M, barrier, exact_f32);
    }

    struct InkMppMmArgs {
        int M, N, K, out_stride;
    };
    // Must mirror InkAttnProjFusedParams in ink_metal_codecs.metal exactly.
    struct InkAttnProjFusedParams {
        uint64_t w_off[8];
        uint32_t n_rows[8];
        uint32_t is_f32[8];
        uint32_t x_off4[8];
        uint32_t out_idx[8];
        uint64_t out_off[8];
        uint32_t rowbase[8];
        uint32_t total_rows;
        uint32_t nproj;
        uint32_t pad[2];
    };
    struct InkMppAttnArgs {
        int M, M_pad, slot, pos0, is_swa, swa_win, rel_extent, kv_stride;
        float scale;
        int kv_fp8;
    };
    struct InkTreeAttnArgs {
        int M, slot, anchor_pos, is_swa, swa_win, rel_extent, kv_stride, kv_fp8;
        float scale;
        int pad2;
    };

    void push_f32_to_f16(std::vector<mtl::Dispatch>& ds, const mtl::Arg& src, const mtl::Arg& dst, int n_floats, bool barrier = true) {
        mtl::Dispatch d;
        d.barrier = barrier;
        d.p = &p_mpp_f32_to_f16;
        d.grid[0] = (uint32_t)((n_floats + 1023) / 1024);
        d.tg[0] = 256;
        d.args = {src, dst, mtl::Arg::V(n_floats)};
        ds.push_back(std::move(d));
    }

    void push_mpp_gemm(std::vector<mtl::Dispatch>& ds, const mtl::Arg& w_f16, const mtl::Arg& x_f16, const mtl::Arg& y_f32,
                       int M, int N, int K, int out_stride = -1, bool barrier = true) {
        if (out_stride <= 0) out_stride = N;
        InkMppMmArgs a{M, N, K, out_stride};
        mtl::Dispatch d;
        d.barrier = barrier;
        d.tg[0] = 128;
        if (M <= 16) {
            d.p = &p_mpp_mm_16_64;
            d.grid[0] = (uint32_t)((N + 63) / 64);
            d.grid[1] = (uint32_t)((M + 15) / 16);
        } else if (M <= 32) {
            d.p = &p_mpp_mm_32_64;
            d.grid[0] = (uint32_t)((N + 63) / 64);
            d.grid[1] = (uint32_t)((M + 31) / 32);
        } else if (M >= 128 && N >= 2304) {
            d.p = &p_mpp_mm_64_128;
            d.grid[0] = (uint32_t)((N + 127) / 128);
            d.grid[1] = (uint32_t)((M + 63) / 64);
        } else {
            d.p = &p_mpp_mm_64_64;
            d.grid[0] = (uint32_t)((N + 63) / 64);
            d.grid[1] = (uint32_t)((M + 63) / 64);
        }
        d.args = {w_f16, x_f16, y_f32, mtl::Arg::V(a)};
        ds.push_back(std::move(d));
    }

    void push_dspark_linear(std::vector<mtl::Dispatch>& ds, const std::string& name,
                            const mtl::Arg& x_arg, const mtl::Arg& y_arg, int M, bool barrier = true) {
        const auto& ti = mod->man.get_d(name);
        push_linear(ds, ti, mod->dw(name), x_arg, y_arg, (int)ti.rows(), (int)ti.cols(), M, barrier);
    }

    // Exact top-128 candidates of the logits rows in b_logits [rows, vocab_padded] (#6779 metal port).
    // After forward_batch returns, the rows hold the softcapped logits in unified memory; the three
    // passes run in one extra command buffer and the small results are read back straight from the buffers.
    // Returns false when the scratch cannot grow (the caller then keeps the full-row path).
    bool ensure_topk(int rows) {
        if (rows <= topk_rows_cap) return true;
        const int c = rows < 64 ? 64 : rows;
        mtl::Buffer np1 = cx->alloc((size_t)c * 128 * 128 * 8);
        mtl::Buffer np2 = cx->alloc((size_t)c * 8 * 128 * 8);
        mtl::Buffer nout = cx->alloc((size_t)c * 128 * 8);
        if (!np1.ptr || !np2.ptr || !nout.ptr) return false;
        bd_tk_p1 = np1; bd_tk_p2 = np2; bd_tk_out = nout;
        topk_rows_cap = c;
        return true;
    }

    bool ensure_fused_topk() {
        if (fused_topk_ready) return true;
        // 16 rows x 3136 tiles x 128 keys (51 MB), merge levels shrink fast; a/b sized for level-1.
        bd_tk_part = cx->alloc((size_t)16 * 3136 * 128 * 8);
        bd_fk_a    = cx->alloc((size_t)16 * 3136 * 128 * 8);
        bd_fk_b    = cx->alloc((size_t)16 * 256 * 128 * 8);
        bd_fk_out  = cx->alloc((size_t)16 * 128 * 8);
        if (!bd_tk_part.ptr || !bd_fk_a.ptr || !bd_fk_b.ptr || !bd_fk_out.ptr) return false;
        fused_topk_ready = 1;
        return true;
    }

    // launches pass1 + two merges; the caller reads keys from bd_tk_out / flags from bd_tk_fin (unified memory).
    // V must be the row stride used by b_logits rows (vocab_unpadded values, NOT the padded stride).
    void run_topk(int rows, int V) {
        ink2::tl::TlFrame tlf;
        if (ink2::tl::on()) ink2::tl::open(tlf, "topk", rows, 0);
        ink2::tl::TlGuard tlg(tlf);
        std::memset(bd_tk_fin.ptr, 1, (size_t)rows * sizeof(int));
        std::vector<mtl::Dispatch> ds;
        {
            mtl::Dispatch d;
            d.p = &p_topk_pass1;
            d.grid[0] = 128; d.grid[1] = (uint32_t)rows;
            d.tg[0] = 256;
            d.args = {mtl::Arg::B(b_logits), mtl::Arg::B(bd_tk_p1), mtl::Arg::B(bd_tk_fin), mtl::Arg::V(V)};
            ds.push_back(std::move(d));
        }
        {
            mtl::Dispatch d;
            d.p = &p_topk_merge;
            d.grid[0] = 8; d.grid[1] = (uint32_t)rows;
            d.tg[0] = 256;
            d.args = {mtl::Arg::B(bd_tk_p1), mtl::Arg::B(bd_tk_p2),
                      mtl::Arg::V(128), mtl::Arg::V(16), mtl::Arg::V(8)};
            ds.push_back(std::move(d));
        }
        {
            mtl::Dispatch d;
            d.p = &p_topk_merge;
            d.grid[0] = 1; d.grid[1] = (uint32_t)rows;
            d.tg[0] = 256;
            d.args = {mtl::Arg::B(bd_tk_p2), mtl::Arg::B(bd_tk_out),
                      mtl::Arg::V(8), mtl::Arg::V(8), mtl::Arg::V(1)};
            ds.push_back(std::move(d));
        }
        last_gpu_ms += tl_run_graph(ds) * 1e3;
    }

    // Execute ONE complete 48-visit Inkling-2-Mini forward pass for batch `step` in a SINGLE Metal command buffer!
    bool forward_batch(const InkBatchStep& step, float* logits_out, int32_t* argmax_out, std::string& err, float* prob_out = nullptr) {
        const int M = step.M;
        if (M <= 0 || M > max_batch) { err = "invalid batch M=" + std::to_string(M); return false; }
        const bool is_tree = step.is_tree;
        // INK_TIMELINE=<file>: one frame per forward cycle. GPU time accumulates via the
        // tl_run_graph* wrappers; enc covers the dispatch-list build + host uploads.
        ink2::tl::TlFrame tlf;
        if (ink2::tl::on()) ink2::tl::open(tlf, "fwd", M, is_tree ? 1 : 0);
        ink2::tl::TlGuard tlg(tlf);
        if (is_tree) {
            if (M > 32 || (int)step.tree_parent.size() != M || (int)step.tree_anc_mask.size() != M) {
                err = "invalid tree batch M=" + std::to_string(M);
                return false;
            }
            std::memcpy(b_tree_parent.ptr, step.tree_parent.data(), (size_t)M * sizeof(int32_t));
            std::memcpy(b_tree_anc_mask.ptr, step.tree_anc_mask.data(), (size_t)M * sizeof(uint32_t));
        }
        const auto& c = mod->man.c;
        const int D = c.hidden;
        const int block_stride = max_batch * D;
        const int M_stride = M * D;

        // Upload batch metadata + build per-slot token index lists for race-free multi-slot ShortConv
        std::memcpy(b_slot_ids.ptr, step.slot_ids.data(), (size_t)M * 4);
        std::memcpy(b_pos.ptr, step.pos.data(), (size_t)M * 4);
        std::memcpy(b_tok_ids.ptr, step.tok_ids.data(), (size_t)M * 4);
        if (!step.is_img.empty()) {
            std::memcpy(b_is_img.ptr, step.is_img.data(), (size_t)M);
            if (!step.img_embeds.empty()) {
                std::memcpy(b_img_emb.ptr, step.img_embeds.data(), (size_t)M * D * 4);
            }
        } else {
            std::memset(b_is_img.ptr, 0, (size_t)M);
        }

        // INK_ZSLOOM write mask: within one step, only the maximum-position row of each
        // slot writes the entity registry — concurrent same-slot writers inside one
        // dispatch would race (decode M==1/slot is the reference path where every row
        // writes). Injection itself is race-free (read-only entity, per-head slice RMW).
        const bool zsl_step = zsl_cfg.active() && zsl_cfg.injects() && !is_tree;
        if (zsl_cfg.active() && !is_tree) {
            int wm[512];
            int best_pos[64];
            int best_row[64];
            for (int i = 0; i < 64; ++i) { best_pos[i] = -1; best_row[i] = -1; }
            for (int m = 0; m < M && m < 512; ++m) {
                const int s = step.slot_ids[m];
                wm[m] = 0;
                if (s >= 0 && s < 64 && step.pos[m] >= best_pos[s]) { best_pos[s] = step.pos[m]; best_row[s] = m; }
            }
            for (int s = 0; s < 64; ++s) if (best_row[s] >= 0) wm[best_row[s]] = 1;
            std::memcpy(b_zsl_wmask.ptr, wm, (size_t)M * 4);
        }

        // Group batch token indices by slot (preserving ascending time order within each slot)
        // Counting-sort edition: max_slots is clamped to <=64 at alloc time, so fixed stack
        // arrays replace the per-step unordered_map<vector<int>> heap churn (one map + one
        // vector per active slot on EVERY decode step). Slot emission order becomes
        // deterministic ascending-slot; per-row compute is slot-independent, so logits/
        // argmax outputs are unchanged bit-for-bit. Rows with out-of-range slot ids are
        // dropped here exactly as the downstream max_slots guards would drop them.
        int grp_cnt[64] = {};
        for (int m = 0; m < M; ++m) {
            const int s = step.slot_ids[m];
            if (s >= 0 && s < 64) grp_cnt[s]++;
        }
        int n_active_slots = 0, tok_cursor = 0;
        int* as_p = b_active_slots.as<int>();
        int* off_p = b_slot_tok_off.as<int>();
        int* cnt_p = b_slot_tok_cnt.as<int>();
        int* idx_p = b_slot_tok_idx.as<int>();
        int grp_cur[64];
        for (int s = 0; s < 64; ++s) {
            if (!grp_cnt[s]) continue;
            as_p[n_active_slots] = s;
            off_p[n_active_slots] = tok_cursor;
            cnt_p[n_active_slots] = grp_cnt[s];
            grp_cur[s] = tok_cursor;
            tok_cursor += grp_cnt[s];
            ++n_active_slots;
        }
        for (int m = 0; m < M; ++m) {
            const int s = step.slot_ids[m];
            if (s >= 0 && s < 64) idx_p[grp_cur[s]++] = m;
        }

        // A step is pure-prefill when every active slot contributes >1 NEW tokens. Tree
        // verify steps never qualify: their rows are speculative decode work even when one
        // slot contributes several tokens. This definition is shared by INK_PREFILL_PASSES,
        // INK_DECODE_PASSES and the LoopBridge decode-weight injection so the prefill/decode
        // directions never overlap on the same step. (Computed here because run_visit needs it.)
        bool pure_prefill_step = false;
        if (!is_tree && n_active_slots > 0) {
            pure_prefill_step = true;
            for (int si = 0; si < n_active_slots; ++si) {
                if (cnt_p[si] <= 1) { pure_prefill_step = false; break; }
            }
        }

        static const bool tprof = std::getenv("INK_TPROF") != nullptr;
        const double tp_t0 = tprof ? mtl::now_s() : 0.0;
        std::vector<mtl::Dispatch> ds;
        ds.reserve(2400);

        // LoopBridge one-shot prefill->decode fold (Cut-1): at the first decode-phase step
        // a prefilled-but-not-yet-folded slot contributes to, prepend the KV fold + tail-copy
        // dispatches so they complete before any attention of this step reads the rebuilt
        // cache (default barrier=true serializes every dispatch in order).
        //
        // Trigger definition (spec: "cnt_p >1 -> 1 boundary", extended for speculative decode):
        //   decodeish  = the slot contributes exactly one token in this non-tree step
        //                (M==1 decode), OR this is a tree-verify step (verify rows are decode
        //                work even though one slot contributes several rows);
        //   seen_prefill = the slot contributed >1 tokens in some earlier non-tree step
        //                (a real prompt prefill happened);
        //   fold_rows  = step.pos of the slot's first token = the number of positions that
        //                were fully written by prefill; rows beyond that are decode territory.
        // A slot whose entire prompt fits one step never folds (len-1 prompts have no
        // prefill rows). Multi-turn KV-reuse semantics are out of scope by design: any
        // interleaved decode rows written before the fold would be transformed by the
        // linear remap - the supported flow is prompt-prefill -> fold -> decode, which is
        // what the serving stack produces per slot.
        if (has_loopbridge) {
            for (int si = 0; si < n_active_slots; ++si) {
                const int s = as_p[si];
                if (s < 0 || s >= max_slots) continue;
                const bool decodeish = is_tree || cnt_p[si] == 1;
                if (decodeish && lb_seen_prefill[s] && !lb_folded[s]) {
                    int fold_rows = step.pos[off_p[si]];
                    if (fold_rows > 0) {
                        if (fold_rows > max_ctx) fold_rows = max_ctx;
                        emit_loopbridge_fold(ds, s, fold_rows);
                    }
                    lb_folded[s] = 1;
                }
                if (!is_tree && cnt_p[si] > 1) lb_seen_prefill[s] = 1;
            }
        }

        // INK_PREFILL_KV_MODE=memcpy replication (yoco-prefill P1): same one-shot boundary
        // trigger as the LoopBridge fold — prepend the pass-KV/conv replication dispatches
        // so they complete before this step's attention reads the rebuilt slots. Rows up to
        // the slot's current position were written by pure-prefill pass-0-only forwards;
        // rows at/after it are decode territory written natively per pass.
        // Known simplification (measurement-arm scope): rows written by MIXED steps
        // (decode+prefill in one step run all passes) inside the prompt range are also
        // overwritten with pass-0 copies; single-turn benchmark flows produce none.
        if (pkv_memcpy_active) {
            for (int si = 0; si < n_active_slots; ++si) {
                const int s = as_p[si];
                if (s < 0 || s >= max_slots) continue;
                const bool decodeish = is_tree || cnt_p[si] == 1;
                if (decodeish && pkv_seen_prefill[s] && !pkv_replicated[s]) {
                    int rep_rows = step.pos[off_p[si]];
                    if (rep_rows > 0) {
                        if (rep_rows > max_ctx) rep_rows = max_ctx;
                        emit_prefill_kv_replicate(ds, s, rep_rows, pkv_src_pass);
                    }
                    pkv_replicated[s] = 1;
                }
                // Only pure-prefill rows are pass-reduced. Multi-token rows inside mixed
                // steps run all passes and must not by themselves arm the replication.
                if (!is_tree && cnt_p[si] > 1 && pure_prefill_step) pkv_seen_prefill[s] = 1;
            }
        }

        // LoopBridge Cut-2 decode-weight gate for the whole step: adapter loaded AND this
        // is a decode-phase step. Drives the message/output query table swaps outside
        // run_visit (per-visit projection/router/gate injection uses run_visit's own lb_dec).
        const bool lb_dec_step = has_loopbridge && !pure_prefill_step;

        auto copy_buf = [&](const mtl::Buffer& src, size_t src_off, const mtl::Buffer& dst, size_t dst_off, int n_floats) {
            // Simple copy via ink_add or direct? Use a tiny zero-overhead kernel or copy through ink_rms?
            // Better: add a 1-line ink_copy or use ink_add with zero? Let's encode copy using ink_add? No, we need exact copy!
            // Actually, let's check: we can do exact copy with buffer offsets directly in the next kernel OR a tiny copy kernel!
            (void)src; (void)src_off; (void)dst; (void)dst_off; (void)n_floats;
        };
        (void)copy_buf;

        // 1. Embedding + embed_norm (bypassing embed_norm for Vision image tokens!)
        {
            const auto& eti = mod->man.get("model.llm.embed.weight");
            mtl::Dispatch d;
            d.grid[0] = (uint32_t)M;
            d.tg[0] = 256;
            if (eti.fmt == FMT_BF16) {
                d.p = &p_emb_bf16;
                d.args = {mod->tw("model.llm.embed.weight"), mod->tw("model.llm.embed_norm.weight"),
                          mtl::Arg::B(b_tok_ids), mtl::Arg::B(b_is_img), mtl::Arg::B(b_img_emb), mtl::Arg::B(b_cur)};
            } else {
                d.p = &p_emb_q8;
                d.args = {mod->tw("model.llm.embed.weight"), mod->tw("model.llm.embed_norm.weight"),
                          mtl::Arg::B(b_tok_ids), mtl::Arg::B(b_is_img), mtl::Arg::B(b_img_emb), mtl::Arg::B(b_cur),
                          mtl::Arg::V(c.vocab_padded)};
            }
            ds.push_back(std::move(d));
        }

        // Helper: GPU copy M*D floats from src_arg to dst_arg using a 2-op-free dedicated dispatch (ink_copy -> wait, let's use ink_add? No, let's track buffer pointers directly or add ink_copy in ops.metal!)
        // Wait: we can track logical buffer bindings AND only copy when saving to b_blocks[slot] / b_prelude / b_taps4!
        // Let's add `ink_copy` to `ink_metal_ops.metal` (4 lines) so saving block snapshots & DSpark taps is 1 trivial dispatch!

        // Helper for 1 physical layer visit (ip, visit, pass_idx)
        int n_blocks = 0;
        int prelude_n_blocks = 0;

        auto push_copy = [&](const mtl::Arg& src, const mtl::Arg& dst, int n_floats, bool barrier = true) {
            mtl::Dispatch d;
            d.barrier = barrier;
            d.p = &p_copy_f32;
            d.grid[0] = (uint32_t)((n_floats + 255) / 256);
            d.tg[0] = 256;
            d.args = {src, dst, mtl::Arg::V(n_floats)};
            ds.push_back(std::move(d));
        };

        // INK_NOFAKEBARRIER=1 (T4-P0, default OFF): relax the false-serialization
        // barrier pairs proven disjoint in research/t4-p0-barrier-analysis.md.
        // Scheduling only — no kernel input/output changes, bitwise-identical by
        // construction (same bytes in, same bytes out; only wave overlap changes).
        //   1. tap captures (DSpark/HTAP) are emitted at the attention tail instead
        //      of the visit head: they ride the wo-projection window, which
        //      sconv4_attn_res already waits on — zero added serialization points.
        //   2. pass-boundary bank copies run as one concurrent copy group.
        //   3. qr_clip is emitted after kv_store (disjoint pair) so kv_store only
        //      waits on the sconv K/V it actually reads.
        //   4. the prefill block-snapshot copy joins the splitk-red window.
        static const bool nofake = [] {
            const char* e = std::getenv("INK_NOFAKEBARRIER");
            return e && e[0] && e[0] != '0' && std::string(e) != "off";
        }();
        if (nofake) {
            static bool nfb_witness = [] {
                std::fprintf(stderr, "[ink NOFAKEBARRIER] T4-P0 false-barrier elimination active "
                                     "(tap-defer + bank-copy group + qr_clip/kv reorder + prefill copyA join)\n");
                return true;
            }();
            (void)nfb_witness;
        }

        static FILE* tapdump_fp = [] {
            const char* p = std::getenv("INK_TAPDUMP");
            return p ? std::fopen(p, "ab") : nullptr;
        }();

        // INK_HTAP=<file>[,visits=a,b,c]: hidden-state tap of b_cur at configurable visits
        // (LoopSkim pass-boundary probe). Defaults to pass-boundary starts 18,30 (+6 shallow):
        // b_cur at the START of a visit is exactly what a shallow draft readout consumes.
        // fp32 rows are appended per batch row: [pos:int32 tok:int32 tag:int32 hidden fp32[D]] per target.
        static FILE* htap_fp = [] {
            const char* spec = std::getenv("INK_HTAP");
            if (!spec || !spec[0]) return (FILE*)nullptr;
            std::string fspec = spec;
            const size_t comma = fspec.find(',');
            std::string fpath = (comma == std::string::npos) ? fspec : fspec.substr(0, comma);
            return std::fopen(fpath.c_str(), "ab");
        }();
        static const std::vector<int> htap_visits = [] {
            std::vector<int> v;
            const char* spec = std::getenv("INK_HTAP");
            if (!spec) return v;
            const char* vp = std::strstr(spec, "visits=");
            if (vp) {
                const char* s = vp + 7;
                while (*s && (std::isdigit((unsigned char)*s) || *s == ',')) {
                    v.push_back((int)std::strtol(s, (char**)&s, 10));
                    if (*s == ',') ++s;
                }
            } else {
                v = {6, 18, 30, 42};  // shallow control + pass0/pass1/pass2 boundary starts
            }
            return v;
        }();
        static std::vector<int> htap_slot_of;  // visit -> target index, built once
        // Effective (visit, dump-slot) pairs actually captured; populated once below.
        // Declared here so the post-graph dump loop can read them. Legacy mode: slot == tap
        // index 0..3. Sweep mode (INK_TAP_VISITS): indices 4..15 map to slots 8..19.
        static std::vector<int> htap_eff_visits;
        static std::vector<int> htap_eff_slots;
        if (htap_fp && htap_slot_of.empty()) {
            htap_slot_of.assign(64, -1);
            // INK_TAP_VISITS (outcome-probe sweep extension): replaces the INK_HTAP visit list
            // with an explicit sweep set. Tokens:
            //   "pass3"      -> all 12 core-layer visits of the final loop pass
            //                   (core_start + (num_passes-1)*ncore + (ip-core_start), ip in core)
            //   <int>        -> a physical layer id read in the final loop pass (core ip in
            //                   [core_start,core_end) maps like pass3 above; coda ip in
            //                   [core_end,n_phys) maps to its once-per-step coda visit;
            //                   prelude ip < core_start is its fixed prelude visit)
            //   v<int>       -> a raw visit id, no remapping
            // Storage: tap index 0..3 -> b_htap slots 0..3 (legacy layout), tap indices 4..15
            // -> slots 8..19; slots 4..6 stay reserved for the pass-exit rows so the default
            // (no INK_TAP_VISITS) capture is bit-identical to before. Max 16 sweep visits.
            // A <file>.sweepmeta.json sidecar maps dump tags (= slots) to visit ids, written
            // only in sweep mode.
            const bool sweep_on = std::getenv("INK_TAP_VISITS") != nullptr;
            if (!sweep_on) {
                for (int i = 0; i < (int)htap_visits.size() && i < 8; ++i) {
                    if (htap_visits[i] >= 0 && htap_visits[i] < 64) {
                        htap_slot_of[htap_visits[i]] = i;
                        htap_eff_visits.push_back(htap_visits[i]);
                        htap_eff_slots.push_back(i);
                    }
                }
            } else {
                const int ncore = c.core_end - c.core_start;
                const int lastpass = c.num_passes - 1;
                auto visit_of_phys_final = [&](int ip) -> int {
                    if (ip < 0 || ip >= c.n_phys) return -1;
                    if (ip < c.core_start) return ip;
                    if (ip < c.core_end) return c.core_start + lastpass * ncore + (ip - c.core_start);
                    return c.core_start + c.alloc_passes * ncore + (ip - c.core_end);
                };
                std::vector<int> wanted;
                std::string spec(std::getenv("INK_TAP_VISITS"));
                size_t at = 0;
                while (at <= spec.size()) {
                    size_t nx = spec.find(',', at);
                    std::string one = spec.substr(at, nx == std::string::npos ? nx : nx - at);
                    if (one == "pass3") {
                        for (int ip = c.core_start; ip < c.core_end; ++ip)
                            wanted.push_back(visit_of_phys_final(ip));
                    } else if (!one.empty()) {
                        if (one[0] == 'v') {
                            wanted.push_back((int)std::strtol(one.c_str() + 1, nullptr, 10));
                        } else {
                            wanted.push_back(visit_of_phys_final((int)std::strtol(one.c_str(), nullptr, 10)));
                        }
                    }
                    if (nx == std::string::npos) break;
                    at = nx + 1;
                }
                int ti = 0;
                for (int v : wanted) {
                    if (ti >= 16) break;
                    if (v < 0 || v >= 64 || v >= c.n_visits) continue;
                    const int sloti = (ti < 4) ? ti : (ti < 16 ? 4 + ti : -1);  // ti 4..15 -> slots 8..19
                    if (sloti < 0 || htap_slot_of[v] >= 0) { ++ti; continue; }
                    htap_slot_of[v] = sloti;
                    htap_eff_visits.push_back(v);
                    htap_eff_slots.push_back(sloti);
                    ++ti;
                }
                if (!htap_eff_visits.empty()) {
                    const char* hspec = std::getenv("INK_HTAP");
                    std::string fspec = hspec ? hspec : "";
                    const size_t comma = fspec.find(',');
                    std::string mp = (comma == std::string::npos ? fspec : fspec.substr(0, comma)) + ".sweepmeta.json";
                    FILE* mf = std::fopen(mp.c_str(), "w");
                    if (mf) {
                        std::fprintf(mf, "{\"format\":1,\"tag_is_slot\":true,\"map\":[");
                        for (size_t k = 0; k < htap_eff_visits.size(); ++k)
                            std::fprintf(mf, "%s{\"slot\":%d,\"visit\":%d}", k ? "," : "", htap_eff_slots[k], htap_eff_visits[k]);
                        std::fprintf(mf, "]}\n");
                        std::fclose(mf);
                    }
                }
            }
            std::fprintf(stderr, "[ink HTAP] capturing %zu visits -> %s%s\n", htap_eff_visits.size(), std::getenv("INK_HTAP"),
                         sweep_on ? " (INK_TAP_VISITS sweep)" : "");
        }
        static const bool htap_parallel = [] {
            const char* e = std::getenv("INK_HTAP_PARALLEL");
            return e && e[0] != '0';
        }();
        const bool htap_on = htap_fp && !is_tree && M <= 8 && (n_active_slots == 1 || htap_parallel);

        // INK_QKV_TAP=<file>: per-visit raw q/k/v projection capture for the pass-convergence
        // probe (DAS-MatureV ripeness gate). Tap point is the PROJECTION OUTPUT in b_q/b_k_raw/
        // b_v_raw — before the k/v shortconv, q L2-clip/tau, and before any normalization.
        // Semantics: q = in3[0] @ wq_du; k/v = attn-input hidden @ wk_dv/wv_dv (no rope exists
        // in this model; positional signal lives in the relbias r head, which is not tapped).
        // Per-step binary record appended to <file>; a <file>.meta.json sidecar describes the
        // layout. Gated to M==1, single slot, non-tree decode; when unset, zero added dispatches
        // and zero host work (bitwise-identical default path).
        static FILE* qkvtap_fp = [] {
            const char* p = std::getenv("INK_QKV_TAP");
            return (p && p[0]) ? std::fopen(p, "ab") : nullptr;
        }();
        static const char* qkvtap_path_env = std::getenv("INK_QKV_TAP");
        const bool qkvtap_on = qkvtap_fp && !is_tree && M == 1 && n_active_slots == 1;
        const int qkvtap_qd = c.n_head * c.head_dim;
        const int qkvtap_kvd = c.n_kv * c.head_dim;
        const int qkvtap_stride = qkvtap_qd + 2 * qkvtap_kvd;
        if (qkvtap_on) {
            static bool qkv_witness = [] {
                std::fprintf(stderr, "[ink QKV_TAP] per-visit raw projection capture -> %s (M==1 decode only)\n",
                             std::getenv("INK_QKV_TAP"));
                return true;
            }();
            (void)qkv_witness;
        }

        // INK_TOPK_DUMP=<file>: per-step export of the INK_TRACE_EXPERTS b_topk_trace buffer
        // (already captured per visit on GPU) so harnesses can compute per-pass expert-set
        // overlap without parsing the aggregated stderr lines. Binary steps + sidecar meta.
        static FILE* topkdump_fp = [] {
            const char* p = std::getenv("INK_TOPK_DUMP");
            return (p && p[0]) ? std::fopen(p, "ab") : nullptr;
        }();
        // TKD3 (2026-12-13, supersedes same-day TKD2): the gate widens from M==1 to M<=16 —
        // verify-window rows ARE the EcoSpec label stream, and wave29 already made the
        // router path fill b_topk_trace per-row for M>1 (rows laid flat [row][k]).
        // v3 vs v2: M per-row pos deltas (pos[m] - pos[0], int32) are written between the
        // header and the expert block. Chain partial rejects break pos linearity
        // (pos[m] == pos0 + m only for the full-accept window), so v2 rows could not be
        // joined offline without a wrong-key assumption; the deltas make every row's true
        // verify position exact for both chain windows and prefill chunks.
        // M<=16: production beam-tree verify windows reach INK_VERIFY_ROW_CAP=16 rows.
        const bool topkdump_on = topkdump_fp && trace_experts && !is_tree && M <= 16 && n_active_slots == 1;

        // INK_ACTCAP=<file>: per-step capture of the attention-projection INPUT rows —
        // the final normalized bytes in b_in3 exactly as consumed by wq/wk/wv (and the
        // r/sink/gate/sconv projections). Purpose: GPTQ/error-feedback Hessian calibration
        // for the int4 attention-quantization rescue path — vanilla int4 SNR ~19-21dB is
        // fixed by the quantizer alone, so input-aware error feedback is the only honest
        // fallback arm if the H1 quality gate fails (design/trunk-int4-quality-gate-prereg.md).
        // Layout: per visit [3 slots, D fp32] row-0 captures; slots are q/k/v inputs.
        // SWA !has_msgs layers genuinely share slot 0 — the slot-1/2 copies then duplicate
        // slot 0 bytes (documented in the meta sidecar: consumer should dedup by is_swa flag).
        // INK_RMSFUSE_ATTN (off by default) writes the post-norm bytes back into b_in3,
        // so the capture is correct in both modes. When unset: zero added dispatches,
        // zero host work — bitwise-identical default path.
        static FILE* actcap_fp = [] {
            const char* p = std::getenv("INK_ACTCAP");
            return (p && p[0]) ? std::fopen(p, "ab") : nullptr;
        }();
        static const char* actcap_path_env = std::getenv("INK_ACTCAP");
        const bool actcap_on = actcap_fp && !is_tree && M == 1 && n_active_slots == 1;
        const int actcap_stride = 3 * D;   // floats per visit record
        if (actcap_on) {
            static bool actcap_witness = [] {
                std::fprintf(stderr, "[ink ACTCAP] attention-projection input capture -> %s (M==1 decode only)\n",
                             std::getenv("INK_ACTCAP"));
                return true;
            }();
            (void)actcap_witness;
        }

        std::vector<int> visit_start;   // ds index where each visit begins, INK_SEGPROF

        // INK_ATTN_TAP=<dir>: debug-only attention-probability capture for cross-pass
        // correlation measurement (GLM-style pass-index reuse probe). Tapped visits get an
        // extra ink_attn_tap_ref dispatch right after the fused attention; after run_graph
        // completes, the per-position softmax masses (indexed by ring slot) are dumped to
        // <dir>/attn_tap_v<V>.bin records. Gated to M <= 8 rows, single slot, non-tree.
        // INK_ATTN_TAP_VISITS overrides the default target set (comma-separated visit ids).
        static const char* attn_tap_dir_env = std::getenv("INK_ATTN_TAP");
        const bool attn_tap_on = attn_tap_enabled &&
                                 !is_tree && M <= kTapRowCap && n_active_slots == 1;
        int tap_slot_of[64];
        int tap_visit_list[8];
        int n_tap_targets = 0;
        for (int i = 0; i < 64; ++i) tap_slot_of[i] = -1;
        if (attn_tap_on) {
            static int cached_visits[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
            static int cached_n = -1;
            if (cached_n < 0) {
                cached_n = 0;
                if (const char* ov = std::getenv("INK_ATTN_TAP_VISITS")) {
                    std::string spec(ov);
                    size_t at = 0;
                    while (at < spec.size() && cached_n < kTapMaxSlots) {
                        size_t nx = spec.find(',', at);
                        std::string one = spec.substr(at, nx == std::string::npos ? nx : nx - at);
                        if (!one.empty()) {
                            int v = std::atoi(one.c_str());
                            if (v >= 0 && v < c.n_visits) cached_visits[cached_n++] = v;
                        }
                        if (nx == std::string::npos) break;
                        at = nx + 1;
                    }
                } else {
                    // Default: first SWA loop-core physical layer + first global loop-core
                    // physical layer, each across passes 0/1/2. Visits: pass p, core layer
                    // ip is visit c.core_start + p*(c.core_end-c.core_start) + (ip-c.core_start).
                    const int ncore = c.core_end - c.core_start;
                    int swa_ip = -1, glob_ip = -1;
                    for (int ip = c.core_start; ip < c.core_end; ++ip) {
                        if (swa_ip < 0 && c.is_swa[ip]) swa_ip = ip;
                        if (glob_ip < 0 && !c.is_swa[ip]) glob_ip = ip;
                    }
                    for (int ip : {swa_ip, glob_ip}) {
                        if (ip < 0) continue;
                        for (int p_idx = 0; p_idx < c.num_passes && cached_n < kTapMaxSlots; ++p_idx) {
                            cached_visits[cached_n++] = c.core_start + p_idx * ncore + (ip - c.core_start);
                        }
                    }
                }
                if (attn_tap_dir_env) {
                    fprintf(stderr, "[ink ATTN_TAP] dir=%s targets (%d):", attn_tap_dir_env, cached_n);
                    for (int i = 0; i < cached_n; ++i) fprintf(stderr, " v%d", cached_visits[i]);
                    fprintf(stderr, " ring=%d rows<=%d\n", swa_ring, kTapRowCap);
                }
            }
            n_tap_targets = cached_n;
            for (int i = 0; i < cached_n; ++i) {
                tap_visit_list[i] = cached_visits[i];
                if (cached_visits[i] >= 0 && cached_visits[i] < 64) tap_slot_of[cached_visits[i]] = i;
            }
        }
        auto run_visit = [&](int ip, int visit, int pass_idx, bool has_msgs) {
            visit_start.push_back((int)ds.size());
            // LoopBridge Cut-2 decode-delta gate: adapter loaded, this is a decode-phase
            // step (not pure prefill), and the layer is in the adapted range 6..23.
            // Pure-prefill steps keep base weights exactly (ToggleLoRALinear state['on']=false).
            const bool lb_dec = has_loopbridge && !pure_prefill_step && ip >= 6;
            // INK_GATEB deep-cache read remap: shallow pass-0 attention reads final-pass KV.
            int vread = visit;
            const int mirror_src = coda_mirror_src(visit);
            if (mirror_src >= 0) vread = mirror_src;
            if (gateb_deep && pass_idx == 0 &&
                visit >= c.core_start && visit < c.core_start + c.alloc_passes * (c.core_end - c.core_start)) {
                const int clen = c.core_end - c.core_start;
                vread = visit + (c.alloc_passes - 1) * clen;
                if (vread >= c.n_visits) vread = visit;  // defensive: allocation must already cover it
            }
            // Capture DSpark tap if visit in {5, 23, 41}
            // INK_NOFAKEBARRIER: the copies are DEFERRED to the attention tail (after the
            // wo projection, before sconv4_attn_res). b_cur is not written anywhere between
            // the visit head and sconv4_attn_res (norms/projections/attention write scratch
            // only), so the captured bytes are identical; the copies then overlap the
            // wo-projection window, which sconv4_attn_res's true-dependency barrier already
            // drains — the read-only bypass becomes serialization-free instead of inserting
            // an extra drain/refill seam between the previous visit's moe_red8 and this
            // visit's attn_res_mix_norm. Default path: emit in place, bit-identical order.
            struct TapDefer { const mtl::Buffer* dst; size_t dst_off; };
            std::vector<TapDefer> tap_defers;
            auto queue_or_push_tap_copy = [&](const mtl::Buffer& dst, size_t dst_off) {
                if (nofake) tap_defers.push_back({&dst, dst_off});
                else push_copy(mtl::Arg::B(b_cur), mtl::Arg::B(dst, dst_off), M_stride);
            };
            if ((step.capture_taps && use_dspark) || getenv("INK_DFLASH_FD") || tapdump_fp) {
                for (int ti = 0; ti < 3; ++ti) {
                    if (visit == c.dspark_taps[ti]) {
                        queue_or_push_tap_copy(b_taps4, (size_t)ti * M_stride * 4);
                    }
                }
            }
            // Capture INK_HTAP hidden-state tap at configurable visits (b_cur at visit START)
            if (htap_on && visit >= 0 && visit < 64 && htap_slot_of[visit] >= 0) {
                queue_or_push_tap_copy(b_htap, (size_t)htap_slot_of[visit] * M_stride * 4);
            }

            const std::string p = "model.llm.layers." + std::to_string(ip);
            const bool is_swa = (c.is_swa[ip] != 0);
            const int save_ring = (step.record_verify_ring && M <= 32) ? 1 : 0;

            // Fused attention-projection eligibility, hoisted above the controller/norm
            // emission so the has_msgs q/k/v rms_norm dispatches can be skipped when the
            // norm is folded into the projection kernel's x read side (INK_RMSFUSE_ATTN).
            // apf_fused is true exactly when the attention projections below will take the
            // fused single-dispatch path (NOT the MPP GEMM path, not the unfused fallback).
            const bool apf_trunk_is_q8 = (mod->man.get(p + ".attn.wq_du.weight").fmt == FMT_Q8ROW);
            const int apf_mpp_trunk_min_m = is_apple10 ? (apf_trunk_is_q8 ? 5 : 4) : 16;
            const bool apf_mpp = use_mpp && use_mpp_trunk_f16 && M >= apf_mpp_trunk_min_m;
            static const bool apf_want = [] {
                const char* e = std::getenv("INK_FUSE_ATTN");
                return !(e && (std::string(e) == "0" || std::string(e) == "off"));
            }();
            static const bool apf_rms_want = [] {
                const char* e = std::getenv("INK_RMSFUSE_ATTN");
                return e && e[0] && e[0] != '0' && std::string(e) != "off";
            }();
            const bool apf_fuse_m1 = apf_want && M == 1;
            const bool apf_fuse_mv = apf_want && M >= 2 && M <= 8;
            bool apf_fused = !apf_mpp && (apf_fuse_m1 || apf_fuse_mv) && D == 2304;
            {
                const char* apf_names[8] = {".attn.wq_du.weight", ".attn.wk_dv.weight", ".attn.wv_dv.weight",
                                            ".attn.wr_du.weight", ".attn.attn_sink_proj.weight", ".attn.gate_attn.weight",
                                            ".attn.k_sconv.weight_proj", ".attn.v_sconv.weight_proj"};
                const int apf_nproj = is_swa ? 6 : 8;
                for (int i = 0; apf_fused && i < apf_nproj; ++i) {
                    const auto& ti = mod->man.get(p + apf_names[i]);
                    const bool okfmt = (ti.fmt == FMT_Q8ROW || ti.fmt == FMT_F32 || ti.fmt == FMT_SF4 || ti.fmt == FMT_I4G64S);
                    if (!okfmt || (int)ti.cols() != D || (ti.rows() % 4) != 0) apf_fused = false;
                    if (apf_fuse_mv && ti.fmt == FMT_SF4) apf_fused = false;
                }
            }
            // INK_RMSFUSE_ATTN: fold the has_msgs q/k/v input RMSNorms into the fused
            // projection kernel (ink_attnproj_fused_norm_mv1/_mv replicate the reduction
            // and elementwise order of ink_rms_norm bit-for-bit; see codecs.metal).
            // Active only on the has_msgs path where the pre-norm activations live in
            // b_cat slots written by the controller gain/forget kernel. Default OFF:
            // bit-identical to the pre-fusion behavior either way.
            // has_msgs only: on the !has_msgs path attn_res_mix_norm writes the already-
            // normed rows directly into b_in3 and b_cat is never populated, so folding is
            // impossible (and there is no standalone rms_norm to eliminate there anyway).
            const bool apf_rms = apf_rms_want && apf_fused && has_msgs;

            // ctrlgate pass-bias wiring: the controllers fire once per messaged pass,
            // so pass_slot = (pass_idx - 1) mod 2 matches the training-side per-gate
            // counter (0 = pass-1 messages, 1 = pass-2). kind j: 0=attn(q) 1=k 2=v 3=mlp.
            const int cg_slot = (pass_idx - 1) & 1;
            const int cg_ll = ip - c.core_start;
            auto cg_pair = [&](int kind) -> mtl::Arg {
                return mtl::Arg::B(b_ctrlgate_bias, ctrlgate_pair_bytes(kind, cg_ll, cg_slot));
            };
            const mtl::Arg cg_has = mtl::Arg::V(has_ctrlgate_bias);

            // Attention-Residual mix + optional 3-way concurrent loop controllers + input RMSNorm
            // Fused attn_res_mix_norm eliminates ~90 barriers/token when !has_msgs!
            if (!has_msgs) {
                if (ip == 0) {
                    mtl::Dispatch d;
                    d.p = &p_rms_norm; d.grid[0] = (uint32_t)M; d.tg[0] = 256;
                    d.args = {mtl::Arg::B(b_cur), mod->tw(p + ".attn_norm.weight"), mtl::Arg::B(b_in3), mtl::Arg::V(D)};
                    ds.push_back(std::move(d));
                } else {
                    const int nq = is_swa ? 1 : 3;
                    mtl::Dispatch d;
                    d.p = &p_attn_res_mix_norm; d.grid[0] = (uint32_t)M; d.tg[0] = 256;
                    mtl::Arg nw0 = is_swa ? mod->tw(p + ".attn_norm.weight") : mod->tw(p + ".q_input_norm.weight");
                    mtl::Arg nw1 = is_swa ? nw0 : mod->tw(p + ".k_input_norm.weight");
                    mtl::Arg nw2 = is_swa ? nw0 : mod->tw(p + ".v_input_norm.weight");
                    d.args = {mtl::Arg::B(b_blocks), mtl::Arg::B(b_cur),
                              (lb_dec ? mtl::Arg::B(b_lb_attnq, (size_t)lb_attnq_off[ip] * 4) : mod->tw("model.llm.attn_res.attn_queries." + std::to_string(ip - 1))),
                              nw0, nw1, nw2, mtl::Arg::B(b_in3),
                              mtl::Arg::V(n_blocks), mtl::Arg::V(block_stride), mtl::Arg::V(M_stride), mtl::Arg::V(nq)};
                    ds.push_back(std::move(d));
                }
            } else {
                const int nq = is_swa ? 1 : 3;
                {
                    // Runs CONCURRENTLY with the cross-pass b_msgs attn_res_mix (disjoint inputs & outputs -> -24 barriers!)
                    mtl::Dispatch d;
                    d.barrier = false;
                    d.p = &p_attn_res_mix; d.grid[0] = (uint32_t)M; d.tg[0] = 256;
                    int boff = 0;
                    d.args = {mtl::Arg::B(b_blocks), mtl::Arg::B(b_cur),
                              (lb_dec ? mtl::Arg::B(b_lb_attnq, (size_t)lb_attnq_off[ip] * 4) : mod->tw("model.llm.attn_res.attn_queries." + std::to_string(ip - 1))),
                              mtl::Arg::B(b_in3),
                              mtl::Arg::V(n_blocks), mtl::Arg::V(block_stride), mtl::Arg::V(M_stride),
                              mtl::Arg::V(nq), mtl::Arg::V(boff)};
                    ds.push_back(std::move(d));
                }
                // Run all 3 (attn, k, v) controllers CONCURRENTLY in 3 barriers instead of 9 (saves 144+ barriers/tok)!
                const char* cnames[3] = {"attn", "k", "v"};
                const char* nnames[3] = {"q_input_norm.weight", "k_input_norm.weight", "v_input_norm.weight"};
                for (int j = 0; j < 3; ++j) {
                    const size_t src_off = is_swa ? 0 : ((size_t)j * M_stride * 4);
                    const size_t moff = (size_t)j * M_stride * 4;
                    const size_t coff = (size_t)j * (size_t)M * 2 * D * 4;
                    mtl::Dispatch d;
                    d.barrier = (j == 0);
                    d.p = &p_ctrl_cat; d.grid[0] = (uint32_t)M; d.tg[0] = 256;
                    d.args = {mtl::Arg::B(b_in3, src_off), mtl::Arg::B(b_msgs, moff), mtl::Arg::B(b_cat, coff)};
                    ds.push_back(std::move(d));
                }
                if (M > 8) {
                    if (use_mpp && use_mpp_trunk_f16) {
                        const int ci = ip - c.core_start;
                        push_f32_to_f16(ds, mtl::Arg::B(b_cat), mtl::Arg::B(b_mpp_x_f16), 3 * M * 2 * D, true);
                        for (int j = 0; j < 3; ++j) {
                            const size_t xoff = (size_t)j * (size_t)M * 2 * D * 2;
                            const size_t goff = (size_t)j * (size_t)M * c.gate_rank * 4;
                            push_mpp_gemm(ds, mtl::Arg::B(w_ctrl_dn_f16[ci][j]), mtl::Arg::B(b_mpp_x_f16, xoff),
                                          mtl::Arg::B(b_ctrl_gate, goff), M, c.gate_rank, 2 * D, c.gate_rank, (j == 0));
                        }
                        // LoopBridge Cut-2: q/k/v message-gate down_proj deltas (correct the
                        // fp32 gate rows before the fp16 conversion feeds gain/forget).
                        if (lb_dec) emit_lb_gate_delta(ds, ip, M, 0, 3);
                        push_f32_to_f16(ds, mtl::Arg::B(b_ctrl_gate), mtl::Arg::B(b_mpp_x_f16), 3 * M * c.gate_rank, true);
                        for (int j = 0; j < 3; ++j) {
                            const size_t goff = (size_t)j * (size_t)M * c.gate_rank * 2;
                            const size_t gf_off = (size_t)j * (size_t)M * 2 * D * 4;
                            push_mpp_gemm(ds, mtl::Arg::B(w_ctrl_gf_f16[ci][j]), mtl::Arg::B(b_mpp_x_f16, goff),
                                          mtl::Arg::B(b_cat, gf_off), M, 2 * D, c.gate_rank, 2 * D, (j == 0));
                        }
                        const int order[3] = {1, 2, 0};
                        for (int oi = 0; oi < 3; ++oi) {
                            const int j = is_swa ? order[oi] : oi;
                            const size_t src_off = is_swa ? 0 : ((size_t)j * M_stride * 4);
                            const size_t dst_off = (size_t)j * M_stride * 4;
                            const size_t moff = (size_t)j * M_stride * 4;
                            const size_t gf_off = (size_t)j * (size_t)M * 2 * D * 4;
                            std::string nkey = is_swa ? (p + ".attn_norm.weight") : (p + "." + nnames[j]);
                            mtl::Dispatch df;
                            df.barrier = (oi == 0) || (is_swa && oi == 2);
                            df.p = &p_mpp_ctrl_fuse_gf; df.grid[0] = (uint32_t)M; df.tg[0] = 256;
                            df.args = {mtl::Arg::B(b_in3, src_off), mtl::Arg::B(b_msgs, moff),
                                       mtl::Arg::B(b_cat, gf_off), mod->tw(nkey), mtl::Arg::B(b_in3, dst_off),
                                       cg_pair(j), cg_has};
                            ds.push_back(std::move(df));
                        }
                    } else {
                        for (int j = 0; j < 3; ++j) {
                            const size_t coff = (size_t)j * (size_t)M * 2 * D * 4;
                            const size_t goff = (size_t)j * (size_t)M * c.gate_rank * 4;
                            push_trunk_linear(ds, p + ".controllers." + cnames[j] + ".down_weight",
                                              mtl::Arg::B(b_cat, coff), mtl::Arg::B(b_ctrl_gate, goff), M, -1, (j == 0));
                        }
                        if (lb_dec) emit_lb_gate_delta(ds, ip, M, 0, 3);
                        // Run ALL 3 (attn, k, v) gain & forget GEMMs CONCURRENTLY into b_cat[0..5], then 3-way concurrent fuse_norm (-96 barriers)!
                        for (int j = 0; j < 3; ++j) {
                            const size_t goff = (size_t)j * (size_t)M * c.gate_rank * 4;
                            const size_t sg_off = (size_t)(2 * j + 0) * M_stride * 4;
                            const size_t sf_off = (size_t)(2 * j + 1) * M_stride * 4;
                            push_trunk_linear(ds, p + ".controllers." + cnames[j] + ".gain_weight",
                                              mtl::Arg::B(b_ctrl_gate, goff), mtl::Arg::B(b_cat, sg_off), M, -1, (j == 0));
                            push_trunk_linear(ds, p + ".controllers." + cnames[j] + ".forget_weight",
                                              mtl::Arg::B(b_ctrl_gate, goff), mtl::Arg::B(b_cat, sf_off), M, -1, false);
                        }
                        const int order[3] = {1, 2, 0};
                        for (int oi = 0; oi < 3; ++oi) {
                            const int j = is_swa ? order[oi] : oi;
                            const size_t src_off = is_swa ? 0 : ((size_t)j * M_stride * 4);
                            const size_t dst_off = (size_t)j * M_stride * 4;
                            const size_t moff = (size_t)j * M_stride * 4;
                            const size_t sg_off = (size_t)(2 * j + 0) * M_stride * 4;
                            const size_t sf_off = (size_t)(2 * j + 1) * M_stride * 4;
                            std::string nkey = is_swa ? (p + ".attn_norm.weight") : (p + "." + nnames[j]);
                            mtl::Dispatch df;
                            df.barrier = (oi == 0) || (is_swa && oi == 2);
                            df.p = &p_ctrl_fuse_norm; df.grid[0] = (uint32_t)M; df.tg[0] = 256;
                            df.args = {mtl::Arg::B(b_in3, src_off), mtl::Arg::B(b_msgs, moff),
                                       mtl::Arg::B(b_cat, sg_off), mtl::Arg::B(b_cat, sf_off),
                                       mod->tw(nkey), mtl::Arg::B(b_in3, dst_off),
                                       cg_pair(j), cg_has};
                            ds.push_back(std::move(df));
                        }
                    }
                } else {
                    for (int j = 0; j < 3; ++j) {
                        const size_t coff = (size_t)j * (size_t)M * 2 * D * 4;
                        const size_t goff = (size_t)j * (size_t)M * c.gate_rank * 4;
                        push_trunk_linear(ds, p + ".controllers." + cnames[j] + ".down_weight",
                                          mtl::Arg::B(b_cat, coff), mtl::Arg::B(b_ctrl_gate, goff), M, -1, (j == 0));
                    }
                    if (lb_dec) emit_lb_gate_delta(ds, ip, M, 0, 3);
                    // 40-core parallel ink_ctrl_gf_64 (144 TGs each!) writing to scratch b_cat[0..2] -> ALL 3 run 100% CONCURRENTLY even for is_swa (-12 barriers!)
                    for (int j = 0; j < 3; ++j) {
                        const size_t src_off = is_swa ? 0 : ((size_t)j * M_stride * 4);
                        const size_t dst_off = (size_t)j * M_stride * 4;
                        const size_t moff = (size_t)j * M_stride * 4;
                        const size_t goff = (size_t)j * (size_t)M * c.gate_rank * 4;
                        mtl::Dispatch d;
                        d.barrier = (j == 0);
                        const int gf_fmt = mod->man.get(p + ".controllers." + cnames[j] + ".gain_weight").fmt;
                        const int ff_fmt = mod->man.get(p + ".controllers." + cnames[j] + ".forget_weight").fmt;
                        if ((gf_fmt == FMT_BF16X) != (ff_fmt == FMT_BF16X)) {
                            fprintf(stderr, "[ink_metal] mixed gain/forget weight formats (%s vs %s) for %s controllers.%s\n",
                                    fmt_name(gf_fmt), fmt_name(ff_fmt), p.c_str(), cnames[j]);
                            exit(2);
                        }
                        d.p = (gf_fmt == FMT_BF16X) ? &p_ctrl_gf_64_bf16 : &p_ctrl_gf_64;
                        d.grid[0] = 144; d.grid[1] = (uint32_t)M; d.tg[0] = 256;
                        d.args = {mtl::Arg::B(b_in3, src_off), mtl::Arg::B(b_msgs, moff), mtl::Arg::B(b_ctrl_gate, goff),
                                  mod->tw(p + ".controllers." + cnames[j] + ".gain_weight"),
                                  mod->tw(p + ".controllers." + cnames[j] + ".forget_weight"),
                                  mtl::Arg::B(b_cat, dst_off),
                                  cg_pair(j), cg_has};
                        ds.push_back(std::move(d));
                    }
                    for (int j = 0; j < 3 && !apf_rms; ++j) {
                        const size_t dst_off = (size_t)j * M_stride * 4;
                        std::string nkey = is_swa ? (p + ".attn_norm.weight") : (p + "." + nnames[j]);
                        mtl::Dispatch dn;
                        dn.barrier = (j == 0);
                        dn.p = &p_rms_norm; dn.grid[0] = (uint32_t)M; dn.tg[0] = 256;
                        dn.args = {mtl::Arg::B(b_cat, dst_off), mod->tw(nkey), mtl::Arg::B(b_in3, dst_off), mtl::Arg::V(D)};
                        ds.push_back(std::move(dn));
                    }
                    if (apf_rms) {
                        static bool rmsf_witness = [] {
                            std::fprintf(stderr, "[ink RMSFUSE_ATTN] q/k/v input RMSNorm folded into fused attnproj x-read side "
                                                 "(bitwise replication of ink_rms_norm; pre-norm read from b_cat, post-norm written to b_in3)\n");
                            return true;
                        }();
                        (void)rmsf_witness;
                    }
                }
            }

            // Inputs for Q, K, V: when SWA and !has_msgs, all three share slot 0 of b_in3!
            const mtl::Arg in_q = mtl::Arg::B(b_in3, 0);
            const mtl::Arg in_k = (is_swa && !has_msgs) ? mtl::Arg::B(b_in3, 0) : mtl::Arg::B(b_in3, (size_t)M_stride * 4);
            const mtl::Arg in_v = (is_swa && !has_msgs) ? mtl::Arg::B(b_in3, 0) : mtl::Arg::B(b_in3, (size_t)2 * M_stride * 4);

            // INK_ACTCAP: capture the final b_in3 rows AFTER every writer (attn_res_mix_norm,
            // ctrl_fuse chain, apf_rms fold) and BEFORE the projection dispatches below.
            // barrier=true copies serialize behind the norm writes; the projections they
            // precede read the same bytes, so any ordering correct for the projections is
            // correct for the capture. Probe-only output; default path emits nothing.
            if (actcap_on && visit >= 0 && visit < c.n_visits) {
                const size_t voff = (size_t)visit * actcap_stride * 4;
                for (int j = 0; j < 3; ++j) {
                    const size_t src_off = (is_swa && !has_msgs) ? 0 : ((size_t)j * M_stride * 4);
                    push_copy(mtl::Arg::B(b_in3, src_off), mtl::Arg::B(b_actcap, voff + (size_t)j * D * 4), D);
                }
            }

            // Q, K, V, R, Sinks, GateAttn, k_sconv.weight_proj, v_sconv.weight_proj:
            // Measured exact Apple10 crossover: BF16 mv beats MPP at M<=3, MPP wins at M>=4 (-6.7 ms at M=8!);
            // Q8_ROW 1B mv beats MPP at M<=4 (-4.4 ms at M=1!), MPP wins at M>=5 (-5.8 ms at M=8!).
            const int mpp_trunk_min_m = apf_mpp_trunk_min_m;
            if (use_mpp && use_mpp_trunk_f16 && M >= mpp_trunk_min_m) {
                const bool shared_qkv = (is_swa && !has_msgs);
                const int n_in_floats = (shared_qkv ? 1 : 3) * M_stride;
                push_f32_to_f16(ds, mtl::Arg::B(b_in3, 0), mtl::Arg::B(b_mpp_x_f16, 0), n_in_floats, true);
                const mtl::Arg xq = mtl::Arg::B(b_mpp_x_f16, 0);
                const mtl::Arg xk = shared_qkv ? xq : mtl::Arg::B(b_mpp_x_f16, (size_t)M_stride * 2);
                const mtl::Arg xv = shared_qkv ? xq : mtl::Arg::B(b_mpp_x_f16, (size_t)2 * M_stride * 2);

                const int kv_rows = is_swa ? 1024 : 1056;
                const size_t tmp_k_off = (size_t)M * 6552 * 4;
                const size_t tmp_v_off = (size_t)M * (6552 + 1056) * 4;
                // 3 CONCURRENT Metal 4 Neural Accelerator GEMMs (replaces 6-8 separate dispatches!)
                push_mpp_gemm(ds, mtl::Arg::B(w_qrsg_f16[ip]), xq, mtl::Arg::B(b_mpp_tmp_out, 0), M, 6552, D, 6552, true);
                push_mpp_gemm(ds, mtl::Arg::B(w_k_f16[ip]), xk,
                              is_swa ? mtl::Arg::B(b_k_raw) : mtl::Arg::B(b_mpp_tmp_out, tmp_k_off), M, kv_rows, D, kv_rows, false);
                push_mpp_gemm(ds, mtl::Arg::B(w_v_f16[ip]), xv,
                              is_swa ? mtl::Arg::B(b_v_raw) : mtl::Arg::B(b_mpp_tmp_out, tmp_v_off), M, kv_rows, D, kv_rows, false);
                {
                    int st_q = 6552;
                    mtl::Dispatch dq;
                    dq.barrier = true;
                    dq.p = &p_mpp_split_qrsg; dq.grid[0] = (uint32_t)M; dq.grid[1] = 26; dq.tg[0] = 256;
                    dq.args = {mtl::Arg::B(b_mpp_tmp_out, 0), mtl::Arg::B(b_q), mtl::Arg::B(b_r),
                               mtl::Arg::B(b_sinks), mtl::Arg::B(b_gate_attn), mtl::Arg::V(st_q)};
                    ds.push_back(std::move(dq));
                }
                if (!is_swa) {
                    int hd = 1, st_kv = 1056;
                    mtl::Dispatch dk;
                    dk.barrier = false;
                    dk.p = &p_mpp_split_kv; dk.grid[0] = (uint32_t)M; dk.grid[1] = 5; dk.tg[0] = 256;
                    dk.args = {mtl::Arg::B(b_mpp_tmp_out, tmp_k_off), mtl::Arg::B(b_k_raw), mtl::Arg::B(b_kd_taps),
                               mtl::Arg::V(hd), mtl::Arg::V(st_kv)};
                    ds.push_back(std::move(dk));
                    mtl::Dispatch dv;
                    dv.barrier = false;
                    dv.p = &p_mpp_split_kv; dv.grid[0] = (uint32_t)M; dv.grid[1] = 5; dv.tg[0] = 256;
                    dv.args = {mtl::Arg::B(b_mpp_tmp_out, tmp_v_off), mtl::Arg::B(b_v_raw), mtl::Arg::B(b_vd_taps),
                               mtl::Arg::V(hd), mtl::Arg::V(st_kv)};
                    ds.push_back(std::move(dv));
                }
            } else {
                // ALL 6-8 projections read from b_in3 and write disjoint outputs -> run 100% CONCURRENTLY on Apple Silicon!
                // Fused single-dispatch path: replaces 6-8 small back-to-back GEMV dispatches
                // with one wide kernel so warps from different projections interleave (no
                // drain/refill bubbles between them). Requires Q8_ROW / SF4 / F32 trunk
                // projections and all weights in the shared sec1 buffer.
                // M==1 uses ink_attnproj_fused_mv1 (4 rows/simdgroup); M in [2,8] uses
                // ink_attnproj_fused_mv (2 rows/simdgroup), whose per-row fp32 op sequence is
                // bit-identical to the unfused ink_linear_q8row_mv / ink_linear_f32 kernels
                // because the k-loop trip count and simd_sum tree depend only on K=2304 and the
                // simdgroup width, never on the flattened row total. The SF4 (is_f32==2) branch
                // only exists in the mv1 kernel, so the batch kernel is restricted to Q8/F32
                // projections; any other format falls back to the unfused dispatch sequence.
                const char* ap_names[8] = {".attn.wq_du.weight", ".attn.wk_dv.weight", ".attn.wv_dv.weight",
                                           ".attn.wr_du.weight", ".attn.attn_sink_proj.weight", ".attn.gate_attn.weight",
                                           ".attn.k_sconv.weight_proj", ".attn.v_sconv.weight_proj"};
                const int nproj = is_swa ? 6 : 8;
                const bool fuse_m1 = apf_fuse_m1;
                const bool fuse_mv = apf_fuse_mv;
                bool can_fuse = apf_fused;
                const mtl::Arg xins[8] = {in_q, in_k, in_v, in_q, in_q, in_q, in_k, in_v};
                if (can_fuse) {
                    InkAttnProjFusedParams fp{};
                    const mtl::Buffer* wbuf = mod->tw(p + ".attn.wq_du.weight").buf;
                    const mtl::Buffer* out_bufs[8] = {&b_q, &b_k_raw, &b_v_raw, &b_r, &b_sinks, &b_gate_attn, &b_kd_taps, &b_vd_taps};
                    uint32_t rb = 0;
                    for (int i = 0; i < nproj; ++i) {
                        const std::string nm = p + ap_names[i];
                        const auto& ti = mod->man.get(nm);
                        const mtl::Arg wa = mod->tw(nm);
                        fp.w_off[i] = (uint64_t)wa.off;
                        fp.n_rows[i] = (uint32_t)ti.rows();
                        fp.is_f32[i] = (ti.fmt == FMT_F32) ? 1u : (ti.fmt == FMT_SF4) ? 2u : (ti.fmt == FMT_I4G64S) ? 3u : 0u;
                        fp.x_off4[i] = (uint32_t)(xins[i].off / 4);
                        fp.out_idx[i] = (uint32_t)i;
                        fp.out_off[i] = 0;
                        fp.rowbase[i] = rb;
                        rb += (uint32_t)ti.rows();
                        if (wa.buf != wbuf) can_fuse = false;
                    }
                    fp.nproj = (uint32_t)nproj;
                    fp.total_rows = rb;
                    // x-quant cache (design/xquant-cache-architecture.md): when every
                    // projection in scope is I4G64S, prequantize the b_in3 rows once per
                    // visit (1 or 3 rows at M==1) and run the xq8p fused kernel — int8x4
                    // integer dot replaces fp32 activation math (race-measured 2.1x at
                    // kernel level). Env INK_NO_XQ8P disables for A/B. Activation int8
                    // noise is real: this path is NOT bitwise vs the fp32 fused kernel,
                    // and the H1 gate arbitrates it as an independent arm.
                    static const bool xq8p_disabled = std::getenv("INK_NO_XQ8P") != nullptr;
                    bool all_i4 = can_fuse;
                    if (all_i4) {
                        for (int i = 0; i < nproj; ++i) {
                            const std::string nm = p + ap_names[i];
                            if (mod->man.get(nm).fmt != FMT_I4G64S) { all_i4 = false; break; }
                        }
                    }
                    const bool use_xq8p = all_i4 && !xq8p_disabled && !apf_rms;
                    if (use_xq8p) {
                        const bool shared_qkv = (is_swa && !has_msgs);
                        const int nqrows = (shared_qkv ? 1 : 3) * M;
                        mtl::Dispatch dxq;
                        dxq.barrier = true;
                        dxq.p = &p_xquant_rows;
                        dxq.grid[0] = (uint32_t)nqrows;
                        dxq.tg[0] = 256;
                        int kd = D;
                        dxq.args = {mtl::Arg::B(b_in3, 0), mtl::Arg::B(b_xq, 0), mtl::Arg::B(b_xqs, 0), mtl::Arg::V(kd)};
                        ds.push_back(std::move(dxq));
                    }
                    if (can_fuse) {
                        mtl::Dispatch d;
                        d.barrier = true;
                        int xst = D;
                        // INK_RMSFUSE_ATTN (has_msgs only): the kernel folds the q/k/v input
                        // RMSNorm into its x read side. X = pre-norm b_cat (same slot offsets
                        // as b_in3), XN = b_in3 receives the identical post-norm bytes the
                        // standalone ink_rms_norm would have written, and the per-slot norm
                        // weights are bound separately. Bitwise contract in codecs.metal.
                        const mtl::Arg xbase = apf_rms ? mtl::Arg::B(b_cat, 0) : mtl::Arg::B(b_in3, 0);
                        mtl::Arg nw0 = is_swa ? mod->tw(p + ".attn_norm.weight") : mod->tw(p + ".q_input_norm.weight");
                        mtl::Arg nw1 = is_swa ? nw0 : mod->tw(p + ".k_input_norm.weight");
                        mtl::Arg nw2 = is_swa ? nw0 : mod->tw(p + ".v_input_norm.weight");
                        int mm = M;
                        if (fuse_m1) {
                            d.p = use_xq8p ? &p_attnproj_fused_xq8p : (apf_rms ? &p_attnproj_fused_norm_mv1 : &p_attnproj_fused);
                            d.grid[0] = (rb + 31) / 32;
                            d.tg[0] = 256;
                            d.args = {mtl::Arg::B(*wbuf, 0), use_xq8p ? mtl::Arg::B(b_xq, 0) : xbase,
                                      mtl::Arg::B(*out_bufs[0]), mtl::Arg::B(*out_bufs[1]), mtl::Arg::B(*out_bufs[2]),
                                      mtl::Arg::B(*out_bufs[3]), mtl::Arg::B(*out_bufs[4]), mtl::Arg::B(*out_bufs[5]),
                                      mtl::Arg::B(*out_bufs[6]), mtl::Arg::B(*out_bufs[7]),
                                      mtl::Arg::V(fp), mtl::Arg::V(xst)};
                            if (use_xq8p) {
                                // xq8p mv1 signature: buffer(11) = QS, no x_stride tail
                                d.args.pop_back();
                                d.args.push_back(mtl::Arg::B(b_xqs, 0));
                            } else if (apf_rms) {
                                d.args.push_back(mtl::Arg::B(b_in3, 0));
                                d.args.push_back(nw0);
                                d.args.push_back(nw1);
                                d.args.push_back(nw2);
                                d.args.push_back(mtl::Arg::V(mm));
                            }
                        } else {
                            d.p = use_xq8p ? &p_attnproj_fused_mv_xq8p : (apf_rms ? &p_attnproj_fused_norm_mv : &p_attnproj_fused_mv);
                            d.grid[0] = (rb + 15) / 16;
                            d.tg[0] = 256;
                            d.args = {mtl::Arg::B(*wbuf, 0), use_xq8p ? mtl::Arg::B(b_xq, 0) : xbase,
                                      mtl::Arg::B(*out_bufs[0]), mtl::Arg::B(*out_bufs[1]), mtl::Arg::B(*out_bufs[2]),
                                      mtl::Arg::B(*out_bufs[3]), mtl::Arg::B(*out_bufs[4]), mtl::Arg::B(*out_bufs[5]),
                                      mtl::Arg::B(*out_bufs[6]), mtl::Arg::B(*out_bufs[7]),
                                      mtl::Arg::V(fp), mtl::Arg::V(xst), mtl::Arg::V(mm)};
                            if (use_xq8p) {
                                // xq8p mv signature: buffer(11) = QS, buffer(12) = M — replace x_stride slot
                                d.args.pop_back();  // mm
                                d.args.pop_back();  // xst
                                d.args.push_back(mtl::Arg::B(b_xqs, 0));
                                d.args.push_back(mtl::Arg::V(mm));
                            } else if (apf_rms) {
                                d.args.push_back(mtl::Arg::B(b_in3, 0));
                                d.args.push_back(nw0);
                                d.args.push_back(nw1);
                                d.args.push_back(nw2);
                            }
                        }
                        ds.push_back(std::move(d));
                    }
                }
                if (!can_fuse) {
                    push_trunk_linear(ds, p + ".attn.wq_du.weight", in_q, mtl::Arg::B(b_q), M, -1, true);
                    push_trunk_linear(ds, p + ".attn.wk_dv.weight", in_k, mtl::Arg::B(b_k_raw), M, -1, false);
                    push_trunk_linear(ds, p + ".attn.wv_dv.weight", in_v, mtl::Arg::B(b_v_raw), M, -1, false);
                    push_trunk_linear(ds, p + ".attn.wr_du.weight", in_q, mtl::Arg::B(b_r), M, -1, false);
                    push_trunk_linear(ds, p + ".attn.attn_sink_proj.weight", in_q, mtl::Arg::B(b_sinks), M, -1, false);
                    push_trunk_linear(ds, p + ".attn.gate_attn.weight", in_q, mtl::Arg::B(b_gate_attn), M, -1, false);

                    if (!is_swa) {
                        push_trunk_linear(ds, p + ".attn.k_sconv.weight_proj", in_k, mtl::Arg::B(b_kd_taps), M, -1, false);
                        push_trunk_linear(ds, p + ".attn.v_sconv.weight_proj", in_v, mtl::Arg::B(b_vd_taps), M, -1, false);
                    }
                }
            }

            // LoopBridge Cut-2: decode LoRA on q/k/v/o.gate/rel projections. The base
            // projections are complete in b_q/b_k_raw/b_v_raw/b_gate_attn/b_r on every path
            // above (fused, unfused, and MPP all converge there); the delta GEMVs accumulate
            // onto them in place. fp32 math matches ToggleLoRALinear exactly.
            if (lb_dec) {
                emit_lb_attn_lora(ds, ip, M, in_q, in_k, in_v);
            }

            // Helper: 4-tap causal ShortConv (parallel across M*C for single-slot prefill M >= 16 AND tree mode!)
            auto push_sconv = [&](const mtl::Buffer& xin, size_t sc_off, const mtl::Buffer& dyn,
                                  const mtl::Buffer& hist, const mtl::Buffer& ring, const mtl::Buffer& yout,
                                  int C_ch, int has_dyn, bool first_barrier) {
                if (is_tree) {
                    int s0 = as_p[0];
                    mtl::Dispatch d;
                    d.barrier = first_barrier;
                    d.p = &p_sconv4_tree;
                    d.grid[0] = (uint32_t)M; d.grid[1] = (uint32_t)((C_ch + 255) / 256); d.tg[0] = 256;
                    d.args = {mtl::Arg::B(xin), mtl::Arg::B(mod->static_sconv_buf, sc_off * 4),
                              mtl::Arg::B(dyn), mtl::Arg::B(hist), mtl::Arg::B(b_tree_parent),
                              mtl::Arg::B(ring), mtl::Arg::B(yout),
                              mtl::Arg::V(s0), mtl::Arg::V(C_ch), mtl::Arg::V(has_dyn)};
                    ds.push_back(std::move(d));
                } else if (n_active_slots == 1 && M >= 16 && !save_ring) {
                    int s0 = as_p[0];
                    mtl::Dispatch d1;
                    d1.barrier = first_barrier;
                    d1.p = &p_sconv4_pf;
                    d1.grid[0] = (uint32_t)M; d1.grid[1] = (uint32_t)((C_ch + 255) / 256); d1.tg[0] = 256;
                    d1.args = {mtl::Arg::B(xin), mtl::Arg::B(mod->static_sconv_buf, sc_off * 4),
                               mtl::Arg::B(dyn), mtl::Arg::B(hist), mtl::Arg::B(yout),
                               mtl::Arg::V(s0), mtl::Arg::V(M), mtl::Arg::V(C_ch), mtl::Arg::V(has_dyn)};
                    ds.push_back(std::move(d1));
                    mtl::Dispatch d2;
                    d2.barrier = true;
                    d2.p = &p_sconv4_pf_commit;
                    d2.grid[0] = (uint32_t)((C_ch + 255) / 256); d2.tg[0] = 256;
                    d2.args = {mtl::Arg::B(xin), mtl::Arg::B(hist), mtl::Arg::V(s0), mtl::Arg::V(M), mtl::Arg::V(C_ch)};
                    ds.push_back(std::move(d2));
                } else {
                    mtl::Dispatch d;
                    d.barrier = first_barrier;
                    d.p = &p_sconv4_multi;
                    d.grid[0] = (uint32_t)n_active_slots; d.grid[1] = (uint32_t)((C_ch + 255) / 256); d.tg[0] = 256;
                    d.args = {mtl::Arg::B(xin), mtl::Arg::B(mod->static_sconv_buf, sc_off * 4),
                              mtl::Arg::B(dyn), mtl::Arg::B(hist),
                              mtl::Arg::B(b_active_slots), mtl::Arg::B(b_slot_tok_off), mtl::Arg::B(b_slot_tok_cnt), mtl::Arg::B(b_slot_tok_idx),
                              mtl::Arg::B(yout), mtl::Arg::V(C_ch), mtl::Arg::V(has_dyn),
                              mtl::Arg::B(ring), mtl::Arg::V(save_ring)};
                    ds.push_back(std::move(d));
                }
            };

            // 4-tap causal ShortConv on K & V + Q/R L2 clip & tau (ALL 3 run CONCURRENTLY -> saves 48 barriers!)
            const size_t sc_lbase = (size_t)ip * InkMetalModel::kSconvLayerFloats;
            {
                // INK_QKV_TAP: snapshot raw projection outputs before sconv/clip mutate downstream
                // consumers. barrier=false on all three copies: they only depend on the projection
                // dispatches already ordered above (barrier=true) and write a probe-only buffer no
                // model dispatch ever reads, so they interleave freely with the sconv/clip block.
                if (qkvtap_on && visit >= 0 && visit < c.n_visits) {
                    const size_t voff = (size_t)visit * qkvtap_stride * 4;
                    auto push_nc = [&](const mtl::Buffer& src, size_t dst_off, int n_floats) {
                        mtl::Dispatch d;
                        d.barrier = false;
                        d.p = &p_copy_f32;
                        d.grid[0] = (uint32_t)((n_floats + 255) / 256);
                        d.tg[0] = 256;
                        d.args = {mtl::Arg::B(src), mtl::Arg::B(b_qkvtap, dst_off), mtl::Arg::V(n_floats)};
                        ds.push_back(std::move(d));
                    };
                    push_nc(b_q, voff, qkvtap_qd);
                    push_nc(b_k_raw, voff + (size_t)qkvtap_qd * 4, qkvtap_kvd);
                    push_nc(b_v_raw, voff + (size_t)(qkvtap_qd + qkvtap_kvd) * 4, qkvtap_kvd);
                }
                int C_kv = 1024, has_dyn = is_swa ? 0 : 1, swa_i = is_swa ? 1 : 0;

                // INK_QKVR_FUSE=1 (Target A, docs/inkling-optimization/qkvr-fusion-design.md):
                // one fused dispatch replaces the sconv-K + sconv-V + qr_clip + kv_store chain
                // (4 dispatches / 3 committed barriers -> 1 dispatch / 1 barrier per visit).
                // Bit-exactness verified kernel-level by ink_qkvr_bitwise_check (11/11 cases).
                // Default (env unset/0): the unfused dispatch sequence below is byte-identical
                // to pre-fusion behavior. The M>=16 single-slot prefill path
                // (ink_sconv4_prefill) is excluded from fusion by design.
                static const bool qkvr_fuse = [] {
                    const char* e = std::getenv("INK_QKVR_FUSE");
                    return e && e[0] && e[0] != '0' && std::string(e) != "off";
                }();
                if (qkvr_fuse) {
                    static bool qkvr_witness = [] {
                        std::fprintf(stderr, "[ink QKVR_FUSE] per-visit sconv+qr_clip+kv_store mega-fusion active "
                                             "(linear + tree flavors; prefill M>=16 excluded)\n");
                        return true;
                    }();
                    (void)qkvr_witness;
                }
                const bool prefill_path = (!is_tree && n_active_slots == 1 && M >= 16 && !save_ring);

                if (qkvr_fuse && !prefill_path && !is_tree) {
                    // Linear flavor: grid = (n_active_slots*16 + M*24) TGs x 128 threads.
                    // K/V units are per-(slot, kv-head) with in-TG sequential token order;
                    // QR units per (row, head). b_k/b_v mirrors are still written (the
                    // attention reads only the caches, but the mirrors keep the output
                    // contract identical to the unfused chain).
                    int ns = n_active_slots;
                    mtl::Dispatch df;
                    df.barrier = true;
                    df.p = &p_qkvr_fused;
                    df.grid[0] = (uint32_t)(n_active_slots * 16 + M * c.n_head);
                    df.tg[0] = 128;
                    df.args = {mtl::Arg::B(b_q), mod->tw(p + ".attn.q_l2_clip.scale"),
                               mtl::Arg::B(b_r), mod->tw(p + ".attn.rel_l2_clip.scale"),
                               mtl::Arg::B(b_pos), mtl::Arg::V(swa_i),
                               mtl::Arg::B(b_k_raw), mtl::Arg::B(b_v_raw),
                               mtl::Arg::B(mod->static_sconv_buf, (sc_lbase + InkMetalModel::kSconvKOff) * 4),
                               mtl::Arg::B(mod->static_sconv_buf, (sc_lbase + InkMetalModel::kSconvVOff) * 4),
                               mtl::Arg::B(b_kd_taps), mtl::Arg::B(b_vd_taps), mtl::Arg::V(has_dyn),
                               mtl::Arg::B(sc_hist_k[visit]), mtl::Arg::B(sc_hist_v[visit]),
                               mtl::Arg::B(b_active_slots), mtl::Arg::B(b_slot_tok_off),
                               mtl::Arg::B(b_slot_tok_cnt), mtl::Arg::B(b_slot_tok_idx),
                               mtl::Arg::B(b_k), mtl::Arg::B(b_v),
                               mtl::Arg::B(sc_ring_k[visit]), mtl::Arg::B(sc_ring_v[visit]), mtl::Arg::V(save_ring),
                               mtl::Arg::B(kv_k[visit]), mtl::Arg::B(kv_v[visit]),
                               mtl::Arg::B(b_slot_ids),
                               mtl::Arg::V(visit_kv_stride[visit]), mtl::Arg::V(kv_fp8), mtl::Arg::V(ns)};
                    ds.push_back(std::move(df));
                } else if (qkvr_fuse && is_tree) {
                    // Tree flavor: grid = (M*40) TGs x 128 threads; rows embarrassingly
                    // parallel (tree mode never writes hist). raw_save mirrors = sc_ring_k/v,
                    // the same buffers the unfused tree sconv fills and commit_tree_path reads.
                    int slot0 = as_p[0];
                    mtl::Dispatch dt;
                    dt.barrier = true;
                    dt.p = &p_qkvr_fused_tree;
                    dt.grid[0] = (uint32_t)(M * 40);
                    dt.tg[0] = 128;
                    dt.args = {mtl::Arg::B(b_q), mod->tw(p + ".attn.q_l2_clip.scale"),
                               mtl::Arg::B(b_r), mod->tw(p + ".attn.rel_l2_clip.scale"),
                               mtl::Arg::B(b_pos), mtl::Arg::V(swa_i),
                               mtl::Arg::B(b_k_raw), mtl::Arg::B(b_v_raw),
                               mtl::Arg::B(mod->static_sconv_buf, (sc_lbase + InkMetalModel::kSconvKOff) * 4),
                               mtl::Arg::B(mod->static_sconv_buf, (sc_lbase + InkMetalModel::kSconvVOff) * 4),
                               mtl::Arg::B(b_kd_taps), mtl::Arg::B(b_vd_taps), mtl::Arg::V(has_dyn),
                               mtl::Arg::B(sc_hist_k[visit]), mtl::Arg::B(sc_hist_v[visit]),
                               mtl::Arg::B(b_tree_parent),
                               mtl::Arg::B(sc_ring_k[visit]), mtl::Arg::B(sc_ring_v[visit]),
                               mtl::Arg::B(b_k), mtl::Arg::B(b_v),
                               mtl::Arg::B(tree_k[visit]), mtl::Arg::B(tree_v[visit]),
                               mtl::Arg::V(slot0)};
                    ds.push_back(std::move(dt));
                } else {
                push_sconv(b_k_raw, sc_lbase + InkMetalModel::kSconvKOff, b_kd_taps, sc_hist_k[visit], sc_ring_k[visit], b_k, C_kv, has_dyn, true);
                push_sconv(b_v_raw, sc_lbase + InkMetalModel::kSconvVOff, b_vd_taps, sc_hist_v[visit], sc_ring_v[visit], b_v, C_kv, has_dyn, (!is_tree && n_active_slots == 1 && M >= 16 && !save_ring));

                // qr_clip (in-place b_q/b_r) vs kv_store (reads b_k/b_v, writes KV ring):
                // fully disjoint pair. INK_NOFAKEBARRIER emits qr_clip AFTER kv_store so it
                // overlaps kv_store instead of extending the sconv window kv_store must wait
                // on; default order is bit-identical to the pre-P0 emission sequence.
                auto emit_qr_clip = [&] {
                    mtl::Dispatch dqr;
                    dqr.barrier = false;
                    dqr.p = &p_qr_clip_tau;
                    dqr.grid[0] = (uint32_t)M; dqr.grid[1] = (uint32_t)c.n_head; dqr.tg[0] = 128;
                    dqr.args = {mtl::Arg::B(b_q), mod->tw(p + ".attn.q_l2_clip.scale"),
                                mtl::Arg::B(b_r), mod->tw(p + ".attn.rel_l2_clip.scale"),
                                mtl::Arg::B(b_pos), mtl::Arg::V(swa_i)};
                    ds.push_back(std::move(dqr));
                };
                if (!nofake) emit_qr_clip();

                if (is_tree) {
                    mtl::Dispatch dkv;
                    dkv.barrier = true;
                    dkv.p = &p_kv_store_tree_f16;
                    dkv.grid[0] = (uint32_t)M; dkv.grid[1] = (uint32_t)c.n_kv; dkv.tg[0] = 128;
                    dkv.args = {mtl::Arg::B(b_k), mtl::Arg::B(b_v),
                                mtl::Arg::B(tree_k[visit]), mtl::Arg::B(tree_v[visit])};
                    ds.push_back(std::move(dkv));
                } else if (mirror_src < 0) {
                    // coda-mirror probe: mirrored coda layers do not write their own KV —
                    // attention below reads the prelude mirror source (vread) instead.
                    mtl::Dispatch dkv;
                    dkv.barrier = true;
                    dkv.p = &p_kv_store_f16;
                    dkv.grid[0] = (uint32_t)M; dkv.grid[1] = (uint32_t)c.n_kv; dkv.tg[0] = 128;
                    dkv.args = {mtl::Arg::B(b_k), mtl::Arg::B(b_v),
                                mtl::Arg::B(kv_k[visit]), mtl::Arg::B(kv_v[visit]),
                                mtl::Arg::B(b_slot_ids), mtl::Arg::B(b_pos),
                                mtl::Arg::V(swa_i), mtl::Arg::V(visit_kv_stride[visit]), mtl::Arg::V(kv_fp8)};
                    ds.push_back(std::move(dkv));
                }
                if (nofake) emit_qr_clip();
                }
            }

            // Fused RelPos + Sink 24:8 GQA Flash Attention + sigmoid(gate_attn)
            {
                if (is_tree) {
                    InkTreeAttnArgs ta{};
                    ta.M = M;
                    ta.slot = as_p[0];
                    ta.anchor_pos = step.tree_anchor_pos;
                    ta.is_swa = is_swa ? 1 : 0;
                    ta.swa_win = c.swa_win;
                    ta.rel_extent = c.rel_extent;
                    ta.kv_stride = visit_kv_stride[vread];
                    ta.kv_fp8 = kv_fp8;
                    ta.scale = 1.0f / std::sqrt((float)c.head_dim);
                    mtl::Dispatch d1;
                    d1.p = &p_relpos_tree_gqa_splitk;
                    d1.grid[0] = (uint32_t)M; d1.grid[1] = (uint32_t)c.n_kv; d1.grid[2] = 8u; d1.tg[0] = 128;
                    d1.args = {mtl::Arg::B(b_q), mtl::Arg::B(b_r),
                               mtl::Arg::B(mod->rel_proj_t_f16_buf, (size_t)ip * 1025 * 16 * 2),
                               mtl::Arg::B(kv_k[vread]), mtl::Arg::B(kv_v[vread]),
                               mtl::Arg::B(tree_k[visit]), mtl::Arg::B(tree_v[visit]),
                               mtl::Arg::B(b_pos), mtl::Arg::B(b_tree_anc_mask),
                               mtl::Arg::B(b_attn_part_o), mtl::Arg::B(b_attn_part_ml), mtl::Arg::V(ta)};
                    ds.push_back(std::move(d1));
                    mtl::Dispatch d2;
                    d2.p = &p_relpos_gqa_splitk_red;
                    d2.grid[0] = (uint32_t)M; d2.grid[1] = (uint32_t)c.n_head; d2.tg[0] = 128;
                    d2.args = {mtl::Arg::B(b_attn_part_o), mtl::Arg::B(b_attn_part_ml),
                               mtl::Arg::B(b_sinks), mtl::Arg::B(b_gate_attn), mtl::Arg::B(b_attn_out)};
                    ds.push_back(std::move(d2));
                } else {
                    bool use_mpp_attn = false;
                    if (use_mpp && n_active_slots == 1 && M >= 32) {
                        use_mpp_attn = true;
                        for (int m = 1; m < M; ++m) if (step.pos[m] != step.pos[0] + m) { use_mpp_attn = false; break; }
                    }
                    if (use_mpp_attn) {
                        const int M_pad = (M + 31) & ~31;
                        const float sc = 1.0f / std::sqrt((float)c.head_dim);
                        {
                            mtl::Dispatch dp;
                            dp.p = &p_mpp_prep_qr; dp.grid[0] = (uint32_t)M_pad; dp.grid[1] = 24; dp.tg[0] = 128;
                            dp.args = {mtl::Arg::B(b_q), mtl::Arg::B(b_r), mtl::Arg::B(b_mpp_qh), mtl::Arg::B(b_mpp_rh),
                                       mtl::Arg::V(M), mtl::Arg::V(M_pad), mtl::Arg::V(sc)};
                            ds.push_back(std::move(dp));
                        }
                        InkMppAttnArgs ma{};
                        ma.M = M;
                        ma.M_pad = M_pad;
                        ma.slot = as_p[0];
                        ma.pos0 = step.pos[0];
                        ma.is_swa = is_swa ? 1 : 0;
                        ma.swa_win = c.swa_win;
                        ma.rel_extent = c.rel_extent;
                        ma.kv_stride = visit_kv_stride[vread];
                        ma.scale = sc;
                        ma.kv_fp8 = kv_fp8;
                        mtl::Dispatch da;
                        da.p = &p_mpp_relpos_gqa_pf;
                        da.grid[0] = (uint32_t)(M_pad / 32); da.grid[1] = 24; da.tg[0] = 128;
                        da.args = {mtl::Arg::B(b_mpp_qh), mtl::Arg::B(b_mpp_rh),
                                   mtl::Arg::B(mod->rel_proj_t_f16_buf, (size_t)ip * 1025 * 16 * 2),
                                   mtl::Arg::B(b_sinks), mtl::Arg::B(b_gate_attn),
                                   mtl::Arg::B(kv_k[vread]), mtl::Arg::B(kv_v[vread]),
                                   mtl::Arg::B(b_attn_out), mtl::Arg::V(ma)};
                        ds.push_back(std::move(da));
                    } else {
                        InkAttnArgs aa{};
                        aa.M = M;
                        aa.is_swa = is_swa ? 1 : 0;
                        aa.swa_win = c.swa_win;
                        aa.rel_extent = c.rel_extent;
                        aa.kv_stride = visit_kv_stride[vread];
                        aa.kv_fp8 = kv_fp8;
                        aa.scale = 1.0f / std::sqrt((float)c.head_dim);
                        int max_p = 0;
                        for (int m = 0; m < M; ++m) if (step.pos[m] > max_p) max_p = step.pos[m];
                        const int splitk_min_p = is_apple10 ? 64 : 256;
                        if (M <= 32 && max_p >= splitk_min_p) {
                            mtl::Dispatch d1;
                            d1.p = &p_relpos_gqa_splitk;
                            d1.grid[0] = (uint32_t)M; d1.grid[1] = (uint32_t)c.n_kv; d1.grid[2] = 8u; d1.tg[0] = 128;
                            d1.args = {mtl::Arg::B(b_q), mtl::Arg::B(b_r),
                                       mtl::Arg::B(mod->rel_proj_t_f16_buf, (size_t)ip * 1025 * 16 * 2),
                                       mtl::Arg::B(kv_k[vread]), mtl::Arg::B(kv_v[vread]),
                                       mtl::Arg::B(b_slot_ids), mtl::Arg::B(b_pos),
                                       mtl::Arg::B(b_attn_part_o), mtl::Arg::B(b_attn_part_ml), mtl::Arg::V(aa)};
                            ds.push_back(std::move(d1));
                            mtl::Dispatch d2;
                            d2.p = &p_relpos_gqa_splitk_red;
                            d2.grid[0] = (uint32_t)M; d2.grid[1] = (uint32_t)c.n_head; d2.tg[0] = 128;
                            d2.args = {mtl::Arg::B(b_attn_part_o), mtl::Arg::B(b_attn_part_ml),
                                       mtl::Arg::B(b_sinks), mtl::Arg::B(b_gate_attn), mtl::Arg::B(b_attn_out)};
                            ds.push_back(std::move(d2));
                        } else {
                            mtl::Dispatch da;
                            da.p = &p_relpos_gqa;
                            da.grid[0] = (uint32_t)M; da.grid[1] = (uint32_t)c.n_head; da.tg[0] = 128;
                            da.args = {mtl::Arg::B(b_q), mtl::Arg::B(b_r),
                                       mtl::Arg::B(mod->rel_proj_t_f16_buf, (size_t)ip * 1025 * 16 * 2),
                                       mtl::Arg::B(b_sinks), mtl::Arg::B(b_gate_attn),
                                       mtl::Arg::B(kv_k[vread]), mtl::Arg::B(kv_v[vread]),
                                       mtl::Arg::B(b_slot_ids), mtl::Arg::B(b_pos),
                                       mtl::Arg::B(b_attn_out), mtl::Arg::V(aa)};
                            ds.push_back(std::move(da));
                        }
                    }
                }
            }


            // INK_ZSLOOM loom-zeroshot probe: write this visit's gated attention output
            // slices into the per-slot entity registry, then inject the nearest upstream
            // same-pass entity (layer ll-1) onto attn_out pre-o_proj — gate-output-side,
            // alpha-scaled, router-free (fixed middle head or deterministic-uniform).
            // Loop-core visits only; tree steps skip entirely (undefined per-branch
            // semantics); alpha==0 in the scaling modes emits zero dispatches so the
            // stream is bit-identical to baseline (anti-vacuity). Entities captured are
            // PRE-injection slices: the write dispatch precedes the inject dispatch.
            if (zsl_step && pass_idx >= 0 && pass_idx < ink2::zsl::kPasses &&
                ip >= c.core_start && ip < c.core_end) {
                const int zsl_ll = ip - c.core_start;
                {
                    mtl::Dispatch dw;
                    dw.p = &p_zsloom_write;
                    dw.grid[0] = (uint32_t)M; dw.grid[1] = (uint32_t)ink2::zsl::kHeads; dw.tg[0] = 128;
                    dw.args = {mtl::Arg::B(b_attn_out), mtl::Arg::B(b_zsl_reg),
                               mtl::Arg::B(b_slot_ids), mtl::Arg::B(b_zsl_wmask),
                               mtl::Arg::V(pass_idx), mtl::Arg::V(zsl_ll)};
                    ds.push_back(std::move(dw));
                }
                if (zsl_ll >= 1) {
                    InkZsloomArgs za{};
                    za.pass_idx = pass_idx;
                    za.ll = zsl_ll;
                    za.mode = (int)zsl_cfg.mode;
                    za.pick = (int)zsl_cfg.pick;
                    za.alpha = zsl_cfg.eff_alpha();
                    mtl::Dispatch di;
                    di.p = &p_zsloom_inject;
                    di.grid[0] = (uint32_t)M; di.grid[1] = (uint32_t)ink2::zsl::kHeads; di.tg[0] = 128;
                    di.args = {mtl::Arg::B(b_attn_out), mtl::Arg::B(b_zsl_reg),
                               mtl::Arg::B(b_slot_ids), mtl::Arg::B(b_pos), mtl::Arg::V(za)};
                    ds.push_back(std::move(di));
                }
            }

            // INK_ATTN_TAP: reference attention-probability capture for this visit.
            // Reads the same post-clip q/r + just-stored KV as the fused kernels above;
            // the fused flash paths never materialize weights, so this debug-only kernel
            // recomputes the softmax scoring. barrier=true (Dispatch default) orders it
            // after the KV store of this visit.
            if (attn_tap_on && !is_tree && visit < 64 && tap_slot_of[visit] >= 0) {
                InkAttnArgs aa{};
                aa.M = M;
                aa.is_swa = is_swa ? 1 : 0;
                aa.swa_win = c.swa_win;
                aa.rel_extent = c.rel_extent;
                aa.kv_stride = visit_kv_stride[visit];
                aa.kv_fp8 = kv_fp8;
                aa.scale = 1.0f / std::sqrt((float)c.head_dim);
                aa.pad = swa_ring;  // tap output ring width (positions indexed mod swa_ring)
                mtl::Dispatch dt;
                dt.p = &p_attn_tap_ref;
                dt.grid[0] = (uint32_t)M; dt.grid[1] = (uint32_t)c.n_head; dt.tg[0] = 128;
                dt.args = {mtl::Arg::B(b_q), mtl::Arg::B(b_r),
                           mtl::Arg::B(mod->rel_proj_t_f16_buf, (size_t)ip * 1025 * 16 * 2),
                           mtl::Arg::B(b_sinks),
                           mtl::Arg::B(kv_k[visit]),
                           mtl::Arg::B(b_slot_ids), mtl::Arg::B(b_pos),
                           mtl::Arg::B(b_attn_tap), mtl::Arg::B(b_attn_tap_sink),
                           mtl::Arg::V(aa), mtl::Arg::V(tap_slot_of[visit])};
                ds.push_back(std::move(dt));
            }

            // Output projection wo_ud + FUSED 4-tap attn_sconv + residual/block update (kills 56+ barriers/tok!)
            if (use_mpp && use_mpp_trunk_f16 && M >= mpp_trunk_min_m) {
                push_f32_to_f16(ds, mtl::Arg::B(b_attn_out), mtl::Arg::B(b_mpp_x_f16), M * 3072, true);
                push_mpp_gemm(ds, mtl::Arg::B(w_wo_f16[ip]), mtl::Arg::B(b_mpp_x_f16), mtl::Arg::B(b_wo_raw), M, D, 3072, D, true);
            } else {
                push_trunk_linear(ds, p + ".attn.wo_ud.weight", mtl::Arg::B(b_attn_out), mtl::Arg::B(b_wo_raw), M);
            }
            // LoopBridge Cut-2: o.linear LoRA on the GATED attention output (b_attn_out),
            // accumulated onto b_wo_raw before the attn_sconv consumes it. Inkling2Loop's
            // gate (sigmoid(gate_attn)) is already fused into b_attn_out upstream, matching
            // the reference injection point o_proj.linear input.
            if (lb_dec) {
                emit_lb_olin_lora(ds, ip, M);
            }
            // INK_NOFAKEBARRIER deferred tap-capture emission (see the visit head): the copy
            // joins the open window of the wo projection — pairwise disjoint (wo writes
            // b_wo_raw, the copy reads b_cur and writes a tap buffer no model kernel reads
            // in-step). sconv4_attn_res below carries its own true-dependency barrier, which
            // drains both, so the copy provably completes before the first b_cur overwrite.
            // Values captured are bit-identical to the visit-head emission: nothing between
            // the two emission points writes b_cur.
            for (const auto& td : tap_defers) {
                push_copy(mtl::Arg::B(b_cur), mtl::Arg::B(*td.dst, td.dst_off), M_stride, /*barrier=*/false);
            }
            const bool is_blk = (ip % c.block_size == 0);
            if (is_tree) {
                int s0 = as_p[0], sb_i = is_blk ? 1 : 0;
                mtl::Dispatch d;
                d.p = &p_sconv4_attn_res_tree;
                d.grid[0] = (uint32_t)M; d.grid[1] = (uint32_t)((D + 255) / 256); d.tg[0] = 256;
                d.args = {mtl::Arg::B(b_wo_raw), mtl::Arg::B(mod->static_sconv_buf, (sc_lbase + InkMetalModel::kSconvAttnOff) * 4),
                          mtl::Arg::B(sc_hist_attn[visit]), mtl::Arg::B(b_tree_parent),
                          mtl::Arg::B(sc_ring_attn[visit]), mtl::Arg::B(b_cur),
                          mtl::Arg::B(b_blocks, (size_t)(is_blk ? n_blocks : 0) * block_stride * 4),
                          mtl::Arg::V(s0), mtl::Arg::V(sb_i)};
                ds.push_back(std::move(d));
                if (is_blk) ++n_blocks;
            } else if (n_active_slots == 1 && M >= 16 && !save_ring) {
                push_sconv(b_wo_raw, sc_lbase + InkMetalModel::kSconvAttnOff, b_kd_taps, sc_hist_attn[visit], sc_ring_attn[visit], b_wo, D, 0, true);
                if (is_blk) {
                    // INK_NOFAKEBARRIER: the block-snapshot copy (reads b_cur, writes its own
                    // b_blocks slot) is disjoint from the attention reduce/epilogue window it
                    // now joins; it still completes before the b_wo->cur copy because that
                    // copy's barrier is a true dependency (RAW on b_wo, WAR on b_cur). The
                    // attn-sconv main+commit kernels never read b_blocks/b_cur — verified in
                    // ink_metal_ops.metal ink_sconv4_prefill_single — so no hazard opens.
                    push_copy(mtl::Arg::B(b_cur), mtl::Arg::B(b_blocks, (size_t)n_blocks * block_stride * 4), M_stride,
                              /*barrier=*/!nofake);
                    ++n_blocks;
                    push_copy(mtl::Arg::B(b_wo), mtl::Arg::B(b_cur), M_stride);
                } else {
                    mtl::Dispatch d;
                    d.p = &p_add; d.grid[0] = (uint32_t)((M_stride + 255) / 256); d.tg[0] = 256;
                    d.args = {mtl::Arg::B(b_cur), mtl::Arg::B(b_wo), mtl::Arg::B(b_cur), mtl::Arg::V(M_stride)};
                    ds.push_back(std::move(d));
                }
            } else {
                int sb_i = is_blk ? 1 : 0;
                mtl::Dispatch d;
                d.p = &p_sconv4_attn_res;
                d.grid[0] = (uint32_t)n_active_slots; d.grid[1] = (uint32_t)((D + 255) / 256); d.tg[0] = 256;
                d.args = {mtl::Arg::B(b_wo_raw), mtl::Arg::B(mod->static_sconv_buf, (sc_lbase + InkMetalModel::kSconvAttnOff) * 4),
                          mtl::Arg::B(sc_hist_attn[visit]),
                          mtl::Arg::B(b_active_slots), mtl::Arg::B(b_slot_tok_off), mtl::Arg::B(b_slot_tok_cnt), mtl::Arg::B(b_slot_tok_idx),
                          mtl::Arg::B(b_cur),
                          mtl::Arg::B(b_blocks, (size_t)(is_blk ? n_blocks : 0) * block_stride * 4),
                          mtl::Arg::B(sc_ring_attn[visit]),
                          mtl::Arg::V(sb_i), mtl::Arg::V(save_ring)};
                ds.push_back(std::move(d));
                if (is_blk) ++n_blocks;
            }

            // ---- MoE Sublayer ----
            if (!has_msgs) {
                // Fused attn_res_mix + mlp_norm (kills 24 barriers/tok!)
                mtl::Dispatch d;
                d.p = &p_attn_res_mix_norm; d.grid[0] = (uint32_t)M; d.tg[0] = 256;
                int nq = 1;
                mtl::Arg mnw = mod->tw(p + ".mlp_norm.weight");
                d.args = {mtl::Arg::B(b_blocks), mtl::Arg::B(b_cur),
                          (lb_dec ? mtl::Arg::B(b_lb_mlpq, (size_t)(ip - 6) * 2304 * 4) : mod->tw("model.llm.attn_res.mlp_queries." + std::to_string(ip))),
                          mnw, mnw, mnw, mtl::Arg::B(b_mlp_in),
                          mtl::Arg::V(n_blocks), mtl::Arg::V(block_stride), mtl::Arg::V(M_stride), mtl::Arg::V(nq)};
                ds.push_back(std::move(d));
            } else {
                {
                    mtl::Dispatch d;
                    d.p = &p_attn_res_mix; d.grid[0] = (uint32_t)M; d.tg[0] = 256;
                    int nq = 1, boff = 0;
                    d.args = {mtl::Arg::B(b_blocks), mtl::Arg::B(b_cur),
                              (lb_dec ? mtl::Arg::B(b_lb_mlpq, (size_t)(ip - 6) * 2304 * 4) : mod->tw("model.llm.attn_res.mlp_queries." + std::to_string(ip))),
                              mtl::Arg::B(b_mlp_in),
                              mtl::Arg::V(n_blocks), mtl::Arg::V(block_stride), mtl::Arg::V(M_stride),
                              mtl::Arg::V(nq), mtl::Arg::V(boff)};
                    ds.push_back(std::move(d));
                }
                {
                    mtl::Dispatch d;
                    d.p = &p_ctrl_cat; d.grid[0] = (uint32_t)M; d.tg[0] = 256;
                    d.args = {mtl::Arg::B(b_mlp_in), mtl::Arg::B(b_msgs, (size_t)3 * M_stride * 4), mtl::Arg::B(b_cat)};
                    ds.push_back(std::move(d));
                }
                if (M > 8) {
                    if (use_mpp && use_mpp_trunk_f16) {
                        const int ci = ip - c.core_start;
                        push_f32_to_f16(ds, mtl::Arg::B(b_cat), mtl::Arg::B(b_mpp_x_f16), M * 2 * D, true);
                        push_mpp_gemm(ds, mtl::Arg::B(w_ctrl_dn_f16[ci][3]), mtl::Arg::B(b_mpp_x_f16),
                                      mtl::Arg::B(b_ctrl_gate), M, c.gate_rank, 2 * D, c.gate_rank, true);
                        if (lb_dec) emit_lb_gate_delta(ds, ip, M, 3, 1);
                        push_f32_to_f16(ds, mtl::Arg::B(b_ctrl_gate), mtl::Arg::B(b_mpp_x_f16), M * c.gate_rank, true);
                        push_mpp_gemm(ds, mtl::Arg::B(w_ctrl_gf_f16[ci][3]), mtl::Arg::B(b_mpp_x_f16),
                                      mtl::Arg::B(b_cat), M, 2 * D, c.gate_rank, 2 * D, true);
                        mtl::Dispatch df;
                        df.p = &p_mpp_ctrl_fuse_gf; df.grid[0] = (uint32_t)M; df.tg[0] = 256;
                        df.args = {mtl::Arg::B(b_mlp_in), mtl::Arg::B(b_msgs, (size_t)3 * M_stride * 4),
                                   mtl::Arg::B(b_cat), mod->tw(p + ".mlp_norm.weight"), mtl::Arg::B(b_mlp_in),
                                   cg_pair(3), cg_has};
                        ds.push_back(std::move(df));
                    } else {
                        push_trunk_linear(ds, p + ".controllers.mlp.down_weight", mtl::Arg::B(b_cat), mtl::Arg::B(b_ctrl_gate), M);
                        if (lb_dec) emit_lb_gate_delta(ds, ip, M, 3, 1);
                        push_trunk_linear(ds, p + ".controllers.mlp.gain_weight",
                                          mtl::Arg::B(b_ctrl_gate), mtl::Arg::B(b_wo_raw), M, -1, true);
                        push_trunk_linear(ds, p + ".controllers.mlp.forget_weight",
                                          mtl::Arg::B(b_ctrl_gate), mtl::Arg::B(b_wo), M, -1, false);
                        mtl::Dispatch df;
                        df.p = &p_ctrl_fuse_norm; df.grid[0] = (uint32_t)M; df.tg[0] = 256;
                        df.args = {mtl::Arg::B(b_mlp_in), mtl::Arg::B(b_msgs, (size_t)3 * M_stride * 4),
                                   mtl::Arg::B(b_wo_raw), mtl::Arg::B(b_wo),
                                   mod->tw(p + ".mlp_norm.weight"), mtl::Arg::B(b_mlp_in),
                                   cg_pair(3), cg_has};
                        ds.push_back(std::move(df));
                    }
                } else {
                    push_trunk_linear(ds, p + ".controllers.mlp.down_weight", mtl::Arg::B(b_cat), mtl::Arg::B(b_ctrl_gate), M);
                    if (lb_dec) emit_lb_gate_delta(ds, ip, M, 3, 1);
                    mtl::Dispatch d;
                    const int gf_fmt = mod->man.get(p + ".controllers.mlp.gain_weight").fmt;
                    const int ff_fmt = mod->man.get(p + ".controllers.mlp.forget_weight").fmt;
                    if ((gf_fmt == FMT_BF16X) != (ff_fmt == FMT_BF16X)) {
                        fprintf(stderr, "[ink_metal] mixed gain/forget weight formats (%s vs %s) for %s controllers.mlp\n",
                                fmt_name(gf_fmt), fmt_name(ff_fmt), p.c_str());
                        exit(2);
                    }
                    d.p = (gf_fmt == FMT_BF16X) ? &p_ctrl_gf_64_bf16 : &p_ctrl_gf_64;
                    d.grid[0] = 144; d.grid[1] = (uint32_t)M; d.tg[0] = 256;
                    d.args = {mtl::Arg::B(b_mlp_in), mtl::Arg::B(b_msgs, (size_t)3 * M_stride * 4), mtl::Arg::B(b_ctrl_gate),
                              mod->tw(p + ".controllers.mlp.gain_weight"),
                              mod->tw(p + ".controllers.mlp.forget_weight"),
                              mtl::Arg::B(b_mlp_in),
                              cg_pair(3), cg_has};
                    ds.push_back(std::move(d));
                    mtl::Dispatch dn;
                    dn.p = &p_rms_norm; dn.grid[0] = (uint32_t)M; dn.tg[0] = 256;
                    dn.args = {mtl::Arg::B(b_mlp_in), mod->tw(p + ".mlp_norm.weight"), mtl::Arg::B(b_mlp_in), mtl::Arg::V(D)};
                    ds.push_back(std::move(dn));
                }
            }

            // Router (exact FP32!) + Top-8 (+ fused M==1 moe_plan -> kills 48 barriers!) + MoE
            push_trunk_linear(ds, p + ".mlp.gate.weight", mtl::Arg::B(b_mlp_in), mtl::Arg::B(b_r_logits), M, -1, true, true);
            // LoopBridge Cut-2: router weight delta — logits += mlp_in @ ΔW (ToggleRouterDelta
            // fp32 semantics; expert top-k/correction-bias downstream read the merged logits).
            if (lb_dec) {
                emit_lb_router_delta(ds, ip, M);
            }
            const size_t ex_off = (size_t)ip * c.n_experts * sizeof(InkExpertDev);
            const bool layer_has_gguf = (((layer_gu_mask[ip] | layer_dn_mask[ip]) & (1u << FMT_GGUF_RAW)) != 0);
            static const int mpp_moe_min_override = [] {
                const char* e = std::getenv("INK_MPP_MOE_MIN_M");
                return e ? atoi(e) : -1;
            }();
            int mpp_moe_min_m = is_apple10 ? 10 : 16;
            if (mpp_moe_min_override > 0) mpp_moe_min_m = mpp_moe_min_override;
            if (use_mpp && M >= mpp_moe_min_m && !layer_has_gguf) {
                {
                    mtl::Dispatch d;
                    d.p = &p_router_topk8; d.grid[0] = (uint32_t)M; d.tg[0] = 128;
                    d.args = {mtl::Arg::B(b_r_logits), mod->tw(p + ".mlp.gate.bias"),
                              mtl::Arg::B(b_topk_idx), mtl::Arg::B(b_topk_w), mtl::Arg::V(c.route_scale)};
                    ds.push_back(std::move(d));
                }
                const int P = M * c.top_k;
                const int allow_128 = (M >= 128) ? 1 : 0;
                const int gu_ci = (layer_homog_gu[ip] == 15) ? 0 : (layer_homog_gu[ip] == 16) ? 1 : 2;
                const int dn_ci = (layer_homog_dn[ip] == 15) ? 0 : (layer_homog_dn[ip] == 16) ? 1 : 2;
                {
                    mtl::Dispatch d;
                    d.p = &p_mpp_moe_plan; d.grid[0] = 1; d.tg[0] = 128;
                    d.args = {mtl::Arg::B(b_topk_idx), mtl::Arg::V(P), mtl::Arg::V(allow_128),
                              mtl::Arg::B(b_mpp_srt_pair), mtl::Arg::B(b_mpp_pair_pos),
                              mtl::Arg::B(b_mpp_tiles_128), mtl::Arg::B(b_mpp_tiles_64),
                              mtl::Arg::B(b_mpp_tiles_32), mtl::Arg::B(b_mpp_tiles_16),
                              mtl::Arg::B(b_mpp_meta)};
                    ds.push_back(std::move(d));
                }
                {
                    mtl::Dispatch dg;
                    dg.p = &p_mpp_moe_gather; dg.ind_off = 4 * sizeof(uint32_t); dg.tg[0] = 256; dg.indirect = &b_mpp_meta;
                    dg.args = {mtl::Arg::B(b_mlp_in), mtl::Arg::B(b_mpp_srt_pair), mtl::Arg::B(b_mpp_xs)};
                    ds.push_back(std::move(dg));
                }
                // All 4 exact-binary tile buckets (128, 64, 32, 16) write disjoint rows of HS -> run 100% CONCURRENTLY!
                if (allow_128) {
                    mtl::Dispatch d128;
                    d128.p = &p_mpp_moe_gu_dir[gu_ci][3]; d128.ind_off = 7 * sizeof(uint32_t); d128.tg[0] = 128; d128.indirect = &b_mpp_meta;
                    d128.args = {mod->sec4_arg(0), mtl::Arg::B(mod->expert_dev_buf, ex_off),
                                 mtl::Arg::B(b_mpp_xs), mtl::Arg::B(b_mpp_hs), mtl::Arg::B(b_mpp_tiles_128),
                                 mod->sec4_arg(1), mod->sec4_arg(2), mod->sec4_arg(3)};
                    ds.push_back(std::move(d128));
                }
                {
                    mtl::Dispatch d64;
                    d64.barrier = !allow_128;
                    d64.p = &p_mpp_moe_gu_dir[gu_ci][2]; d64.ind_off = 10 * sizeof(uint32_t); d64.tg[0] = 128; d64.indirect = &b_mpp_meta;
                    d64.args = {mod->sec4_arg(0), mtl::Arg::B(mod->expert_dev_buf, ex_off),
                                mtl::Arg::B(b_mpp_xs), mtl::Arg::B(b_mpp_hs), mtl::Arg::B(b_mpp_tiles_64),
                                mod->sec4_arg(1), mod->sec4_arg(2), mod->sec4_arg(3)};
                    ds.push_back(std::move(d64));
                }
                {
                    mtl::Dispatch d32;
                    d32.barrier = false;
                    d32.p = &p_mpp_moe_gu_dir[gu_ci][1]; d32.ind_off = 13 * sizeof(uint32_t); d32.tg[0] = 128; d32.indirect = &b_mpp_meta;
                    d32.args = {mod->sec4_arg(0), mtl::Arg::B(mod->expert_dev_buf, ex_off),
                                mtl::Arg::B(b_mpp_xs), mtl::Arg::B(b_mpp_hs), mtl::Arg::B(b_mpp_tiles_32),
                                mod->sec4_arg(1), mod->sec4_arg(2), mod->sec4_arg(3)};
                    ds.push_back(std::move(d32));
                }
                {
                    mtl::Dispatch d16;
                    d16.barrier = false;
                    d16.p = &p_mpp_moe_gu_dir[gu_ci][0]; d16.ind_off = 16 * sizeof(uint32_t); d16.tg[0] = 128; d16.indirect = &b_mpp_meta;
                    d16.args = {mod->sec4_arg(0), mtl::Arg::B(mod->expert_dev_buf, ex_off),
                                mtl::Arg::B(b_mpp_xs), mtl::Arg::B(b_mpp_hs), mtl::Arg::B(b_mpp_tiles_16),
                                mod->sec4_arg(1), mod->sec4_arg(2), mod->sec4_arg(3)};
                    ds.push_back(std::move(d16));
                }
                // All 4 w2 buckets (128, 64, 32, 16) write disjoint rows of YE -> run 100% CONCURRENTLY!
                if (allow_128) {
                    mtl::Dispatch d128;
                    d128.p = &p_mpp_moe_dn_dir[dn_ci][3]; d128.ind_off = 7 * sizeof(uint32_t); d128.tg[0] = 128; d128.indirect = &b_mpp_meta;
                    d128.args = {mod->sec4_arg(0), mtl::Arg::B(mod->expert_dev_buf, ex_off),
                                 mtl::Arg::B(b_mpp_hs), mtl::Arg::B(b_mpp_ye), mtl::Arg::B(b_mpp_tiles_128),
                                 mod->sec4_arg(1), mod->sec4_arg(2), mod->sec4_arg(3)};
                    ds.push_back(std::move(d128));
                }
                {
                    mtl::Dispatch d64;
                    d64.barrier = !allow_128;
                    d64.p = &p_mpp_moe_dn_dir[dn_ci][2]; d64.ind_off = 10 * sizeof(uint32_t); d64.tg[0] = 128; d64.indirect = &b_mpp_meta;
                    d64.args = {mod->sec4_arg(0), mtl::Arg::B(mod->expert_dev_buf, ex_off),
                                mtl::Arg::B(b_mpp_hs), mtl::Arg::B(b_mpp_ye), mtl::Arg::B(b_mpp_tiles_64),
                                mod->sec4_arg(1), mod->sec4_arg(2), mod->sec4_arg(3)};
                    ds.push_back(std::move(d64));
                }
                {
                    mtl::Dispatch d32;
                    d32.barrier = false;
                    d32.p = &p_mpp_moe_dn_dir[dn_ci][1]; d32.ind_off = 13 * sizeof(uint32_t); d32.tg[0] = 128; d32.indirect = &b_mpp_meta;
                    d32.args = {mod->sec4_arg(0), mtl::Arg::B(mod->expert_dev_buf, ex_off),
                                mtl::Arg::B(b_mpp_hs), mtl::Arg::B(b_mpp_ye), mtl::Arg::B(b_mpp_tiles_32),
                                mod->sec4_arg(1), mod->sec4_arg(2), mod->sec4_arg(3)};
                    ds.push_back(std::move(d32));
                }
                {
                    mtl::Dispatch d16;
                    d16.barrier = false;
                    d16.p = &p_mpp_moe_dn_dir[dn_ci][0]; d16.ind_off = 16 * sizeof(uint32_t); d16.tg[0] = 128; d16.indirect = &b_mpp_meta;
                    d16.args = {mod->sec4_arg(0), mtl::Arg::B(mod->expert_dev_buf, ex_off),
                                mtl::Arg::B(b_mpp_hs), mtl::Arg::B(b_mpp_ye), mtl::Arg::B(b_mpp_tiles_16),
                                mod->sec4_arg(1), mod->sec4_arg(2), mod->sec4_arg(3)};
                    ds.push_back(std::move(d16));
                }
                {
                    mtl::Dispatch dc;
                    dc.p = &p_mpp_moe_combine; dc.grid[0] = (uint32_t)M; dc.grid[1] = 9; dc.tg[0] = 256;
                    dc.args = {mtl::Arg::B(b_mpp_ye), mtl::Arg::B(b_mpp_pair_pos),
                               mtl::Arg::B(b_topk_w), mtl::Arg::B(b_moe_raw)};
                    ds.push_back(std::move(dc));
                }
                if (is_tree) {
                    int s0 = as_p[0];
                    mtl::Dispatch d;
                    d.p = &p_sconv4_mlp_add_tree;
                    d.grid[0] = (uint32_t)M; d.grid[1] = 9; d.tg[0] = 256;
                    d.args = {mtl::Arg::B(b_moe_raw), mtl::Arg::B(mod->static_sconv_buf, (sc_lbase + InkMetalModel::kSconvMlpOff) * 4),
                              mtl::Arg::B(sc_hist_mlp[visit]), mtl::Arg::B(b_tree_parent),
                              mtl::Arg::B(sc_ring_mlp[visit]), mtl::Arg::B(b_cur), mtl::Arg::V(s0)};
                    ds.push_back(std::move(d));
                } else {
                    push_sconv(b_moe_raw, sc_lbase + InkMetalModel::kSconvMlpOff, b_kd_taps, sc_hist_mlp[visit], sc_ring_mlp[visit], b_moe_out, D, 0, true);
                    {
                        mtl::Dispatch d;
                        d.p = &p_add; d.grid[0] = (uint32_t)((M_stride + 255) / 256); d.tg[0] = 256;
                        d.args = {mtl::Arg::B(b_cur), mtl::Arg::B(b_moe_out), mtl::Arg::B(b_cur), mtl::Arg::V(M_stride)};
                        ds.push_back(std::move(d));
                    }
                }
            } else {
                if (M == 1) {
                    mtl::Dispatch d;
                    d.p = &p_router_topk8_plan_m1; d.grid[0] = 1; d.tg[0] = 128;
                    d.args = {mtl::Arg::B(b_r_logits), mod->tw(p + ".mlp.gate.bias"),
                              mtl::Arg::B(b_topk_idx), mtl::Arg::B(b_topk_w),
                              mtl::Arg::B(b_moe_uexp), mtl::Arg::B(b_moe_uoff), mtl::Arg::B(b_moe_ucnt),
                              mtl::Arg::B(b_moe_pairs), mtl::Arg::B(b_moe_meta), mtl::Arg::V(c.route_scale),
                              mtl::Arg::B(b_moe_done)};
                    ds.push_back(std::move(d));
                    if (trace_experts) {
                        mtl::Dispatch tc;
                        tc.p = &p_copy_f32;
                        tc.grid[0] = (uint32_t)((M * c.top_k + 255) / 256); tc.tg[0] = 256;
                        tc.args = {mtl::Arg::B(b_topk_idx), mtl::Arg::B(b_topk_trace, (size_t)visit * (size_t)max_batch * c.top_k * 4), mtl::Arg::V(M * c.top_k)};
                        ds.push_back(std::move(tc));
                    }
                } else {
                    {
                        mtl::Dispatch d;
                        d.p = &p_router_topk8; d.grid[0] = (uint32_t)M; d.tg[0] = 128;
                        d.args = {mtl::Arg::B(b_r_logits), mod->tw(p + ".mlp.gate.bias"),
                                  mtl::Arg::B(b_topk_idx), mtl::Arg::B(b_topk_w), mtl::Arg::V(c.route_scale)};
                        ds.push_back(std::move(d));
                    }
                    {
                        int P = M * c.top_k;
                        mtl::Dispatch d;
                        d.p = &p_moe_plan; d.grid[0] = 1; d.tg[0] = 128;
                        d.args = {mtl::Arg::B(b_topk_idx), mtl::Arg::V(P),
                                  mtl::Arg::B(b_moe_uexp), mtl::Arg::B(b_moe_uoff), mtl::Arg::B(b_moe_ucnt),
                                  mtl::Arg::B(b_moe_pairs), mtl::Arg::B(b_moe_meta), mtl::Arg::B(b_moe_tiles),
                                  mtl::Arg::B(b_moe_done)};
                        ds.push_back(std::move(d));
                    }
                    if (trace_experts) {
                        // vacuity-audit fix (wave29): the capture previously existed ONLY in the
                        // M==1 branch, so TRACE-B/C (which read M>=2 batches) consumed uninitialized
                        // memory. Copy topk_idx into the per-visit trace rows here too.
                        mtl::Dispatch tc;
                        tc.p = &p_copy_f32;
                        tc.grid[0] = (uint32_t)((M * c.top_k + 255) / 256); tc.tg[0] = 256;
                        tc.args = {mtl::Arg::B(b_topk_idx), mtl::Arg::B(b_topk_trace, (size_t)visit * (size_t)max_batch * c.top_k * 4), mtl::Arg::V(M * c.top_k)};
                        ds.push_back(std::move(tc));
                    }
                }
                static const int moe_mm_min_override = [] {
                    const char* e = std::getenv("INK_MOE_MM_MIN_M");
                    return e ? atoi(e) : 48;
                }();
                const bool use_moe_mm = (M >= moe_mm_min_override);
                if (use_moe_mm) {
                    {
                        mtl::Dispatch d;
                        d.p = (layer_homog_gu[ip] == 15) ? &p_moe_gu_mm_sf4
                            : (layer_homog_gu[ip] == 16) ? &p_moe_gu_mm_mx8 : &p_moe_gu_mm_gen;
                        d.ind_off = 8 * sizeof(uint32_t);
                        d.tg[0] = 256; d.indirect = &b_moe_meta;
                        d.args = {mod->sec4_arg(0), mtl::Arg::B(mod->expert_dev_buf, ex_off), mtl::Arg::B(b_mlp_in),
                                  mtl::Arg::B(b_moe_tiles), mtl::Arg::B(b_moe_uoff), mtl::Arg::B(b_moe_ucnt),
                                  mtl::Arg::B(b_moe_pairs), mtl::Arg::B(b_moe_meta), mtl::Arg::B(b_moe_h),
                                  mod->sec4_arg(1), mod->sec4_arg(2), mod->sec4_arg(3)};
                        ds.push_back(std::move(d));
                    }
                    {
                        mtl::Dispatch d;
                        d.p = (layer_homog_dn[ip] == 15) ? &p_moe_dn_mm_sf4
                            : (layer_homog_dn[ip] == 16) ? &p_moe_dn_mm_mx8 : &p_moe_dn_mm_gen;
                        d.ind_off = 8 * sizeof(uint32_t);
                        d.tg[0] = 256; d.indirect = &b_moe_meta;
                        d.args = {mod->sec4_arg(0), mtl::Arg::B(mod->expert_dev_buf, ex_off), mtl::Arg::B(b_topk_w),
                                  mtl::Arg::B(b_moe_tiles), mtl::Arg::B(b_moe_uoff), mtl::Arg::B(b_moe_ucnt),
                                  mtl::Arg::B(b_moe_pairs), mtl::Arg::B(b_moe_meta), mtl::Arg::B(b_moe_h), mtl::Arg::B(b_moe_yp),
                                  mod->sec4_arg(1), mod->sec4_arg(2), mod->sec4_arg(3)};
                        ds.push_back(std::move(d));
                    }
                } else {
                    // Homogeneous layers use lean specialized kernels; SQ-10 mixed {S2,S3,SF4} uses ultra-lean sk23 (branchless 16-lane w2 + 3.25KB LUTs)!
                    constexpr uint32_t kSk23Mask = (1u << 2) | (1u << 3) | (1u << 15);
                    static const bool skip_moe = std::getenv("INK_SKIP_MOE") != nullptr;
                    // MoE megakernel (INK_MOE_FUSE=1): gu + dn of this layer-visit in ONE dispatch.
                    // dn tiles claim AFTER all gu tickets, spin only on done[e] of their own expert -
                    // dn(e) needs only expert e's h_act, so dn(A) overlaps gu(B) instead of waiting
                    // on the dispatch barrier. Ticket order makes the needed gu work provably running.
                    static const bool fuse_moe = std::getenv("INK_MOE_FUSE") != nullptr
                        && std::string(std::getenv("INK_MOE_FUSE")) != "0";
                    const bool fused_ok = (layer_gu_mask[ip] & ~kSk23Mask) == 0
                                       && (layer_dn_mask[ip] & ~kSk23Mask) == 0;
                    if (!skip_moe && fuse_moe && fused_ok) {
                        static bool fuse_witness = [] {
                            std::fprintf(stderr, "[ink MOE-FUSE] fused gu+dn dispatch active\n");
                            return true;
                        }();
                        (void)fuse_witness;
                        mtl::Dispatch d;
                        d.p = &p_moe_fused; d.grid[0] = 96; d.tg[0] = 256;
                        d.args = {mod->sec4_arg(0), mtl::Arg::B(mod->expert_dev_buf, ex_off), mtl::Arg::B(b_mlp_in),
                                  mtl::Arg::B(b_topk_w),
                                  mtl::Arg::B(b_moe_uexp), mtl::Arg::B(b_moe_uoff), mtl::Arg::B(b_moe_ucnt),
                                  mtl::Arg::B(b_moe_pairs), mtl::Arg::B(b_moe_meta), mtl::Arg::B(b_moe_h), mtl::Arg::B(b_moe_yp),
                                  mtl::Arg::B(b_moe_done),
                                  mod->sec4_arg(1), mod->sec4_arg(2), mod->sec4_arg(3)};
                        ds.push_back(std::move(d));
                    }
                    if (!skip_moe && !(fuse_moe && fused_ok)) {
                        mtl::Dispatch d;
                        static const bool use_lr_gu = std::getenv("INK_MOE_LR") != nullptr;
                        static const bool use_mm_gu = [] { const char* e = std::getenv("INK_MOE_MM"); return !(e && std::string(e) == "0"); }();
                        // INK_MOE_MMA=1 (default OFF): homogeneous sk2/sk3 layers run the
                        // simdgroup-MMA rows-unified kernels (mma-verify-port-design.md).
                        // Same plane for M=1 and verify rows by construction; numerics are
                        // NOT the GEMV bits — this is the self-consistent experimental plane.
                        static const bool use_mma = std::getenv("INK_MOE_MMA") != nullptr
                            && std::string(std::getenv("INK_MOE_MMA")) != "0";
                        if (use_mma) {
                            static bool mma_witness = [] {
                                std::fprintf(stderr, "[ink MOE-MMA] simdgroup-MMA sk23 gu/dn active on homogeneous sk layers "
                                             "(rows-unified experimental numerics plane, NOT the GEMV bits)\n");
                                return true;
                            }();
                            (void)mma_witness;
                        }
                        // INK_MOE_SPARSE=1 (default OFF): at M <= 2 every expert tile is structurally
                        // capped at two live rows (unique top-k experts per row), so homogeneous sk2/sk3
                        // gate/up runs the column-GEMV escape with K split across two threadgroups.
                        // The M=1 decode and verify-row dispatches both select this plane, making the
                        // rows-unified chain property a dispatch invariant rather than a tile-size accident.
                        // Numerics are NOT the production GEMV bits (same experimental-plane discipline
                        // as INK_MOE_MMA). If both experimental gates are set, SPARSE owns M <= 2 and
                        // MMA still owns M >= 3; do not run A/B with both unless that is intentional.
                        // Rows-unified plane: the gate must NOT depend on M — a width-dependent
                        // gate mixes numerics planes across decode/verify batch widths and breaks
                        // --spec-check byte identity (sparse-column-numerics.md §5 G1). Tiles at
                        // large n pay weight re-reads (perf note G2) but stay in one plane.
                        static const bool use_sparse_gu = std::getenv("INK_MOE_SPARSE") != nullptr
                            && std::string(std::getenv("INK_MOE_SPARSE")) != "0";
                        const bool sparse_gu = use_sparse_gu
                            && (layer_homog_gu[ip] == 2 || layer_homog_gu[ip] == 3);
                        if (sparse_gu) {
                            static bool sparse_witness = [] {
                                std::fprintf(stderr, "[ink MOE-SPARSE] column-GEMV sk23 gu + K-split reduce active, all M "
                                             "(rows-unified sparse numerics plane, NOT the GEMV bits)\n");
                                return true;
                            }();
                            (void)sparse_witness;
                            d.p = &p_moe_gu_sk23_sparse;
                            d.ind_off = 20 * sizeof(uint32_t);
                            d.tg[0] = 128; d.indirect = &b_moe_meta;
                            d.args = {mod->sec4_arg(0), mtl::Arg::B(mod->expert_dev_buf, ex_off), mtl::Arg::B(b_mlp_in),
                                      mtl::Arg::B(b_moe_uexp), mtl::Arg::B(b_moe_uoff), mtl::Arg::B(b_moe_ucnt),
                                      mtl::Arg::B(b_moe_pairs), mtl::Arg::B(b_moe_meta), mtl::Arg::B(b_moe_hpart),
                                      mod->sec4_arg(1), mod->sec4_arg(2), mod->sec4_arg(3)};
                            ds.push_back(std::move(d));
                            mtl::Dispatch rd;
                            rd.p = &p_moe_gu_sk23_sparse_red;
                            rd.ind_off = 23 * sizeof(uint32_t);
                            rd.tg[0] = 128; rd.indirect = &b_moe_meta;
                            rd.args = {mod->sec4_arg(0), mtl::Arg::B(mod->expert_dev_buf, ex_off), mtl::Arg::B(b_mlp_in),
                                       mtl::Arg::B(b_moe_uexp), mtl::Arg::B(b_moe_uoff), mtl::Arg::B(b_moe_ucnt),
                                       mtl::Arg::B(b_moe_pairs), mtl::Arg::B(b_moe_meta), mtl::Arg::B(b_moe_hpart), mtl::Arg::B(b_moe_h),
                                       mod->sec4_arg(1), mod->sec4_arg(2), mod->sec4_arg(3)};
                            ds.push_back(std::move(rd));
                        } else if (use_mma && (layer_homog_gu[ip] == 2 || layer_homog_gu[ip] == 3)) { d.p = &p_moe_gu_sk23_mma; d.ind_off = 14 * sizeof(uint32_t); }
                        else if (use_lr_gu && (layer_homog_gu[ip] == 2 || layer_homog_gu[ip] == 3)) { d.p = &p_moe_gu_sk23_lr; d.ind_off = 2 * sizeof(uint32_t); }
                        else if (use_mm_gu && (layer_homog_gu[ip] == 2 || layer_homog_gu[ip] == 3)) {
                            static const bool use_xstg_gu = std::getenv("INK_MOE_XSTG") != nullptr;
                            d.p = use_xstg_gu ? &p_moe_gu_sk23_mm_xstg : &p_moe_gu_sk23_mm;
                            d.ind_off = 2 * sizeof(uint32_t);
                        }
                        else if (layer_homog_gu[ip] == 15)      { d.p = &p_moe_gu_sf4;  d.ind_off = 5 * sizeof(uint32_t); }
                        else if (layer_homog_gu[ip] == 16) { d.p = &p_moe_gu_mx8;  d.ind_off = 2 * sizeof(uint32_t); }
                        else if (layer_homog_gu[ip] == 2)  { d.p = &p_moe_gu_sk2;  d.ind_off = 2 * sizeof(uint32_t); }
                        else if (layer_homog_gu[ip] == 3)  { d.p = &p_moe_gu_sk3;  d.ind_off = 2 * sizeof(uint32_t); }
                        else if (layer_homog_gu[ip] == 4)  { d.p = &p_moe_gu_sk4;  d.ind_off = 2 * sizeof(uint32_t); }
                        else if (layer_homog_gu[ip] == 5)  { d.p = &p_moe_gu_sk5;  d.ind_off = 2 * sizeof(uint32_t); }
                        else if ((layer_gu_mask[ip] & ~kSk23Mask) == 0) {
                            static const bool use_stg = [] { const char* e = std::getenv("INK_MOE_STG"); return e && std::string(e) != "0"; }();
                            static const bool use_lr = std::getenv("INK_MOE_LR") != nullptr;
                            static const bool use_mm = [] { const char* e = std::getenv("INK_MOE_MM"); return !(e && std::string(e) == "0"); }();
                            static const bool use_xstg = std::getenv("INK_MOE_XSTG") != nullptr;
                            d.p = use_lr ? &p_moe_gu_sk23_lr : (use_xstg ? &p_moe_gu_sk23_mm_xstg : (use_mm ? &p_moe_gu_sk23_mm : (use_stg ? &p_moe_gu_sk23_stg : &p_moe_gu_sk23)));
                            d.ind_off = 2 * sizeof(uint32_t);
                        }
                        else                               { d.p = &p_moe_gu;      d.ind_off = 2 * sizeof(uint32_t); }
                        if (!sparse_gu) {
                        d.tg[0] = 256; d.indirect = &b_moe_meta;
                        d.args = {mod->sec4_arg(0), mtl::Arg::B(mod->expert_dev_buf, ex_off), mtl::Arg::B(b_mlp_in),
                                  mtl::Arg::B(b_moe_uexp), mtl::Arg::B(b_moe_uoff), mtl::Arg::B(b_moe_ucnt),
                                  mtl::Arg::B(b_moe_pairs), mtl::Arg::B(b_moe_meta), mtl::Arg::B(b_moe_h),
                                  mod->sec4_arg(1), mod->sec4_arg(2), mod->sec4_arg(3)};
                        ds.push_back(std::move(d));
                        }
                    }
                    if (!skip_moe && !(fuse_moe && fused_ok)) {
                        mtl::Dispatch d;
                        static const bool use_mma_dn = std::getenv("INK_MOE_MMA") != nullptr
                            && std::string(std::getenv("INK_MOE_MMA")) != "0";
                        if (use_mma_dn && (layer_homog_dn[ip] == 2 || layer_homog_dn[ip] == 3)) { d.p = &p_moe_dn_sk23_mma; d.ind_off = 17 * sizeof(uint32_t); }
                        else if (layer_homog_dn[ip] == 15)      { d.p = &p_moe_dn_sf4;  d.ind_off = 11 * sizeof(uint32_t); }
                        else if (layer_homog_dn[ip] == 16) { d.p = &p_moe_dn_mx8;  d.ind_off = 5 * sizeof(uint32_t); }
                        else if (layer_homog_dn[ip] == 2)  { d.p = &p_moe_dn_sk2;  d.ind_off = 2 * sizeof(uint32_t); }
                        else if (layer_homog_dn[ip] == 3)  { d.p = &p_moe_dn_sk3;  d.ind_off = 2 * sizeof(uint32_t); }
                        else if (layer_homog_dn[ip] == 4)  { d.p = &p_moe_dn_sk4;  d.ind_off = 2 * sizeof(uint32_t); }
                        else if (layer_homog_dn[ip] == 5)  { d.p = &p_moe_dn_sk5;  d.ind_off = 2 * sizeof(uint32_t); }
                        else if ((layer_dn_mask[ip] & ~kSk23Mask) == 0) {
                            static const bool use_mm_dn = [] { const char* e = std::getenv("INK_MOE_MM"); return !(e && std::string(e) == "0"); }();
                            d.p = use_mm_dn ? &p_moe_dn_sk23_mm : &p_moe_dn_sk23;
                            d.ind_off = 5 * sizeof(uint32_t);
                        }
                        else                               { d.p = &p_moe_dn;      d.ind_off = 2 * sizeof(uint32_t); }
                        d.tg[0] = 256; d.indirect = &b_moe_meta;
                        d.args = {mod->sec4_arg(0), mtl::Arg::B(mod->expert_dev_buf, ex_off), mtl::Arg::B(b_topk_w),
                                  mtl::Arg::B(b_moe_uexp), mtl::Arg::B(b_moe_uoff), mtl::Arg::B(b_moe_ucnt),
                                  mtl::Arg::B(b_moe_pairs), mtl::Arg::B(b_moe_meta), mtl::Arg::B(b_moe_h), mtl::Arg::B(b_moe_yp),
                                  mod->sec4_arg(1), mod->sec4_arg(2), mod->sec4_arg(3)};
                        ds.push_back(std::move(d));
                    }
                }
                if (is_tree) {
                    {
                        mtl::Dispatch d;
                        d.p = &p_moe_red8; d.grid[0] = (uint32_t)M; d.grid[1] = 9; d.tg[0] = 256;
                        d.args = {mtl::Arg::B(b_moe_yp), mtl::Arg::B(b_moe_raw)};
                        ds.push_back(std::move(d));
                    }
                    int s0 = as_p[0];
                    mtl::Dispatch d;
                    d.p = &p_sconv4_mlp_add_tree;
                    d.grid[0] = (uint32_t)M; d.grid[1] = 9; d.tg[0] = 256;
                    d.args = {mtl::Arg::B(b_moe_raw), mtl::Arg::B(mod->static_sconv_buf, (sc_lbase + InkMetalModel::kSconvMlpOff) * 4),
                              mtl::Arg::B(sc_hist_mlp[visit]), mtl::Arg::B(b_tree_parent),
                              mtl::Arg::B(sc_ring_mlp[visit]), mtl::Arg::B(b_cur), mtl::Arg::V(s0)};
                    ds.push_back(std::move(d));
                } else if (n_active_slots == 1 && M >= 16 && !save_ring) {
                    {
                        mtl::Dispatch d;
                        d.p = &p_moe_red8; d.grid[0] = (uint32_t)M; d.grid[1] = 9; d.tg[0] = 256;
                        d.args = {mtl::Arg::B(b_moe_yp), mtl::Arg::B(b_moe_raw)};
                        ds.push_back(std::move(d));
                    }
                    push_sconv(b_moe_raw, sc_lbase + InkMetalModel::kSconvMlpOff, b_kd_taps, sc_hist_mlp[visit], sc_ring_mlp[visit], b_moe_out, D, 0, true);
                    {
                        mtl::Dispatch d;
                        d.p = &p_add; d.grid[0] = (uint32_t)((M_stride + 255) / 256); d.tg[0] = 256;
                        d.args = {mtl::Arg::B(b_cur), mtl::Arg::B(b_moe_out), mtl::Arg::B(b_cur), mtl::Arg::V(M_stride)};
                        ds.push_back(std::move(d));
                    }
                } else {
                    mtl::Dispatch d;
                    d.p = &p_moe_red8_sconv_add;
                    d.grid[0] = (uint32_t)n_active_slots; d.grid[1] = 9; d.tg[0] = 256;
                    d.args = {mtl::Arg::B(b_moe_yp), mtl::Arg::B(mod->static_sconv_buf, (sc_lbase + InkMetalModel::kSconvMlpOff) * 4),
                              mtl::Arg::B(sc_hist_mlp[visit]),
                              mtl::Arg::B(b_active_slots), mtl::Arg::B(b_slot_tok_off), mtl::Arg::B(b_slot_tok_cnt), mtl::Arg::B(b_slot_tok_idx),
                              mtl::Arg::B(b_cur), mtl::Arg::B(sc_ring_mlp[visit]), mtl::Arg::V(save_ring)};
                    ds.push_back(std::move(d));
                }
            }
        };

        // INK_PASSES: experimental loop-count override (default 0 = use model config).
        // Fixed-3-pass-trained model: fewer passes is OOD; this is for measuring
        // the quality cost of pass reduction with/without LoopCD (arxiv 2610.02185).
        const int passes_override = pass_override != 0 ? pass_override : [] {
            const char* e = std::getenv("INK_PASSES");
            return e ? std::atoi(e) : 0;
        }();
        // Clamp against the allocation ceiling (alloc_passes), not the trained count:
        // running MORE passes than trained is exactly the FP-Solve edited-KV use case,
        // and the per-visit state arrays are sized for it at load time.
        int num_passes_eff = (passes_override >= 1 && passes_override <= c.alloc_passes)
                             ? passes_override : c.num_passes;

        // INK_PREFILL_PASSES: run fewer loop passes on pure-prefill steps (every active
        // slot contributes >1 tokens). Prefill cost in the loop core is ~num_passes x the
        // single-pass cost, so 3->1 is nearly a 3x prompt-processing speedup. Quality
        // caveats: (1) prompt-position keys/values at the skipped pass-2/3 visits are left
        // as zeros/garbage, so decode-time pass-2/3 attention reads incorrect history over
        // the prompt range — exactly the defect FP-Solve-style edited KV is meant to repair;
        // (2) ShortConv 3-lag history at skipped visits is likewise stale. This is an
        // EXPERIMENTAL measurement channel: use it to quantify the speedup/degradation
        // tradeoff before deciding whether the repair stage is worth it. Steps that mix
        // decode tokens with prefill chunks keep the full pass count (correctness first).
        static const int prefill_passes_cfg = [] {
            const char* e = std::getenv("INK_PREFILL_PASSES");
            return e ? std::atoi(e) : 0;
        }();
        if (prefill_passes_cfg >= 1 && prefill_passes_cfg < num_passes_eff && pure_prefill_step) {
            num_passes_eff = prefill_passes_cfg;
            {
                static bool pp_witness = [] {
                    std::fprintf(stderr, "[ink PREFILL-PASSES] reduced prefill passes active cfg=%d\n", prefill_passes_cfg);
                    return true;
                }();
                (void)pp_witness;
            }
        }
        // INK_DECODE_PASSES (Cut-0): independent loop-count for decode-phase steps (any
        // step that is not pure prefill, including tree verify). This is the direction
        // LoopBridge needs: prefill keeps the full trained m passes while decode runs n.
        // Attention reads/writes stay inside the pass-0/1 core visits, so pass-2 slots
        // simply retain their prefill rows - readable as the fold's inputs, never clobbered
        // by decode. Default 0 = unchanged behavior.
        static const int decode_passes_cfg = [] {
            const char* e = std::getenv("INK_DECODE_PASSES");
            return e ? std::atoi(e) : 0;
        }();
        if (!pure_prefill_step && decode_passes_cfg >= 1 && decode_passes_cfg < num_passes_eff) {
            num_passes_eff = decode_passes_cfg;
            static bool dp_witness = [] {
                std::fprintf(stderr, "[ink DECODE-PASSES] reduced decode passes active cfg=%d\n", decode_passes_cfg);
                return true;
            }();
            (void)dp_witness;
        }

        static const float lcd_w_cfg = [] {
            const char* e = std::getenv("INK_LCD_W");
            return e ? std::atof(e) : 0.0f;
        }();
        const bool lcd_w_active = (lcd_w_cfg != 0.0f) && num_passes_eff >= 2;

        // LoopSpec-style early exit (arXiv 2609.17184): on single-row decode forwards with
        // logits requested, flush the command buffer at each pass boundary, unembed the
        // pre-coda hidden state and read top-1 softmax prob; >= tau skips the remaining
        // passes (fewer-loop-visit forward for that token). Pre-coda confidence gates the
        // skip; the post-coda epilogue still produces the final argmax identically to a
        // pass_override=p forward. Disabled for tree/cand/ring/dspark paths.
        static const float ee_tau_env = [] {
            const char* e = std::getenv("INK_EE");
            return e ? std::atof(e) : 0.0f;
        }();
        const float ee_tau = early_exit_tau > 0.0f ? early_exit_tau : ee_tau_env;
        // INK_EE_PROBE=<file>: LoopSkim shallow-readout probe (arxiv 2611.19896).
        // Activates the per-pass-boundary pre-coda argmax computation WITHOUT ever
        // firing the exit (tau is effectively infinite): every pass runs, and after each
        // boundary the host logs (pos, tok, pass, pre_argmax) as JSONL. The final coda
        // argmax is logged as pass=R. Probe mode costs the extra unembed+flush per pass
        // (~1ms each) — measurement-only, never enable in production.
        static FILE* ee_probe_fp = [] {
            const char* e = std::getenv("INK_EE_PROBE");
            return (e && e[0]) ? std::fopen(e, "ab") : (FILE*)nullptr;
        }();
        const bool ee_probe = ee_probe_fp != nullptr;
        const bool ee_ok = (ee_tau > 0.0f || ee_probe) && M == 1 && n_active_slots == 1 &&
                           step.compute_logits && !is_tree && !step.is_tree &&
                           !step.want_topk && !step.capture_taps && !step.record_verify_ring &&
                           step.logits_rows.empty() && step.logits_last_only_idx < 0 &&
                           !attn_tap_enabled &&
                           num_passes_eff >= 2 && c.num_passes >= 3;
        std::vector<int> ee_cuts;      // ds index ending each early pass (check already appended)

        // 2. Prelude: physical layers 0..5 (visits 0..5)
        int visit = 0;
        for (int ip = 0; ip < c.core_start; ++ip) {
            run_visit(ip, visit++, 0, false);
        }

        // 3. Looped Core: physical layers 6..17 x 3 passes (visits 6..41)
        push_copy(mtl::Arg::B(b_cur), mtl::Arg::B(b_prelude), M_stride);
        prelude_n_blocks = n_blocks;  // 1 (from ip=0)
        for (int p_idx = 0; p_idx < num_passes_eff; ++p_idx) {
            int bank_n = 0;
            if (p_idx > 0) {
                // bank = blocks[prelude_n_blocks + 1 .. n_blocks - 1], bank_out = cur
                bank_n = n_blocks - (prelude_n_blocks + 1);
                for (int bi = 0; bi < bank_n; ++bi) {
                    push_copy(mtl::Arg::B(b_blocks, (size_t)(prelude_n_blocks + 1 + bi) * block_stride * 4),
                              mtl::Arg::B(b_bank_blk, (size_t)bi * block_stride * 4), M_stride,
                              /*barrier=*/!(nofake && bi > 0));
                }
                // Bank-copy group (INK_NOFAKEBARRIER): copy bi reads blocks[prelude+1+bi] and
                // writes bank_blk[bi] — disjoint slots pairwise across the group, and disjoint
                // from the cur->bank_out copy (reads cur, writes bank_out). Only the group's
                // entry barrier is load-bearing: bank_out must snapshot the PREVIOUS pass's
                // final b_cur, which copy bi=0's barrier already drains. The prelude->cur copy
                // keeps its barrier (WAR: it overwrites the b_cur bank_out reads).
                // Fallback barrier when bank_n == 0: without copy bi=0 the group has no entry
                // barrier, and the unbarriered cur->bank_out copy would overlap the previous
                // pass's final moe_red8 write of b_cur (RAW) — keep it ordered there.
                push_copy(mtl::Arg::B(b_cur), mtl::Arg::B(b_bank_out), M_stride,
                          /*barrier=*/!(nofake && bank_n > 0));
                push_copy(mtl::Arg::B(b_prelude), mtl::Arg::B(b_cur), M_stride);
                n_blocks = prelude_n_blocks;
            }
            for (int ip = c.core_start; ip < c.core_end; ++ip) {
                if (p_idx > 0) {
                    mtl::Dispatch dm;
                    dm.p = &p_attn_res_mix;
                    dm.grid[0] = (uint32_t)M; dm.tg[0] = 256;
                    int nq = 4, boff = 0;
                    dm.args = {mtl::Arg::B(b_bank_blk), mtl::Arg::B(b_bank_out),
                               (lb_dec_step ? mtl::Arg::B(b_lb_msgq, (size_t)(ip - c.core_start) * 4 * D * 4) : mtl::Arg::B(mod->msg_queries_buf, (size_t)(ip - c.core_start) * 4 * D * 4)),
                               mtl::Arg::B(b_msgs),
                               mtl::Arg::V(bank_n), mtl::Arg::V(block_stride), mtl::Arg::V(M_stride),
                               mtl::Arg::V(nq), mtl::Arg::V(boff)};
                    ds.push_back(std::move(dm));
                }
                run_visit(ip, visit++, p_idx, p_idx > 0);
            }
            if (p_idx == 0 && lcd_w_active) {
                // snapshot pure pass-0 hidden h_1 before pass 1 mutates b_cur
                push_copy(mtl::Arg::B(b_cur), mtl::Arg::B(b_lcd_h1), M_stride);
            }
            // INK_HTAP pass-exit capture (tags 4+p_idx): b_cur at the END of the pass is the
            // true pass output — distinct from the visit-start taps {6,18,30} which all capture
            // the same prelude input (b_cur is reset to prelude at every pass boundary by the
            // bank mechanism, so visit-start taps at pass boundaries are identical by construction;
            // the v1 one-loop/floodgates datasets mislabeled these as per-pass exits — wave39 fix).
            // Slots 4..6 of b_htap are reserved: keep configured visit taps within slots 0..3
            // when pass-exit capture is wanted together (8 slots total).
            if (htap_on && p_idx < 3) {
                push_copy(mtl::Arg::B(b_cur), mtl::Arg::B(b_htap, (size_t)(4 + p_idx) * M_stride * 4), M_stride);
            }
            if (ee_ok && p_idx + 1 < num_passes_eff) {
                // early-exit check: RMSNorm(b_cur, llm.norm) -> b_ee_norm, unembed row 0,
                // deterministic argmax + top-1 softmax prob. Reads pre-coda hidden, same
                // as --agree's probe point (coda is small and monotone on argmax).
                mtl::Dispatch dn;
                dn.p = &p_rms_norm; dn.grid[0] = 1; dn.tg[0] = 256;
                dn.args = {mtl::Arg::B(b_cur), mod->tw("model.llm.norm.weight"),
                           mtl::Arg::B(b_ee_norm), mtl::Arg::V(D)};
                ds.push_back(std::move(dn));
                push_trunk_linear(ds, "model.llm.unembed.weight", mtl::Arg::B(b_ee_norm),
                                  mtl::Arg::B(b_logits), 1, vn);
                mtl::Dispatch da;
                da.p = &p_argmax_prob; da.grid[0] = 1; da.tg[0] = 256;
                da.args = {mtl::Arg::B(b_logits), mtl::Arg::B(b_argmax), mtl::Arg::B(b_argmax_p),
                           mtl::Arg::V(vn), mtl::Arg::V(c.logit_softcap)};
                ds.push_back(std::move(da));
                ee_cuts.push_back((int)ds.size());
            }
        }

        const size_t ee_epilogue_start = ds.size();

        // LoopCD-Hidden: h' = h_R + w*(h_R - h_1). h_R is b_cur at end of final pass;
        // h_1 is pure pass-0 output preserved in b_bank_out (bank_n == 0 during last pass when num_passes == 3
        // because no further pass copies into it; we additionally snapshot h1 into b_lcd_h1 right after pass 0 ends).
        if (lcd_w_active) {
            // One-shot activation witness: a vacuous env-gated feature is a non-gate.
            static bool lcd_witness = [] {
                std::fprintf(stderr, "[ink LCD] LoopCD-Hidden active w=%.3f (h'=h_R+w*(h_R-h_1) pre-coda)\n", lcd_w_cfg);
                return true;
            }();
            (void)lcd_witness;
            mtl::Dispatch d;
            d.p = &p_axpby_lcd; d.grid[0] = (uint32_t)((M_stride + 255) / 256); d.tg[0] = 256;
            d.args = {mtl::Arg::B(b_cur), mtl::Arg::B(b_cur), mtl::Arg::B(b_lcd_h1),
                      mtl::Arg::V(lcd_w_cfg), mtl::Arg::V(M_stride)};
            ds.push_back(std::move(d));
        }

        // 4. Coda: physical layers 18..23 (visits 42..47)
        // The coda layers run ONCE per step regardless of how many loop passes executed,
        // and their KV/ShortConv state lives at the FIXED allocation-time visit numbering
        // (core_start + alloc_passes*12 ..). The continuous `visit` counter only reaches
        // those slots when num_passes_eff == num_passes == alloc_passes; with a reduced
        // pass count (INK_DECODE_PASSES/INK_PREFILL_PASSES/INK_PASSES) the counter would
        // drift into the unused high-pass core slots and the coda KV would land in the
        // wrong per-pass storage. Anchor the numbering explicitly. At the default
        // num_passes_eff == 3 this computes exactly the same 42..47 as before (bit-identical).
        visit = c.core_start + c.alloc_passes * (c.core_end - c.core_start);
        for (int ip = c.core_end; ip < c.n_phys; ++ip) {
            run_visit(ip, visit++, 0, false);
        }

        // 5. Fused Final Output Attention-Residual mix + model.llm.norm
        {
            mtl::Dispatch d;
            d.p = &p_attn_res_mix_norm; d.grid[0] = (uint32_t)M; d.tg[0] = 256;
            int nq = 1;
            mtl::Arg fnw = mod->tw("model.llm.norm.weight");
            d.args = {mtl::Arg::B(b_blocks), mtl::Arg::B(b_cur),
                      (lb_dec_step ? mtl::Arg::B(b_lb_outq) : mod->tw("model.llm.attn_res.output_query")), fnw, fnw, fnw, mtl::Arg::B(b_h_norm),
                      mtl::Arg::V(n_blocks), mtl::Arg::V(block_stride), mtl::Arg::V(M_stride), mtl::Arg::V(nq)};
            ds.push_back(std::move(d));
        }

        // 6. Optional DSpark tap[3] (visit 48 = h_norm) -> populate DSpark context KV & f_rnn on GPU!
        if ((step.capture_taps && use_dspark) || getenv("INK_DFLASH_FD") || tapdump_fp) {
            push_copy(mtl::Arg::B(b_h_norm), mtl::Arg::B(b_taps4, (size_t)3 * M_stride * 4), M_stride);
        }
        if (step.capture_taps && use_dspark) {
            // Compute all 3 layer mixes into b_in3[0..2] + f_rnn into dsp_frnn_tmp CONCURRENTLY (1 barrier instead of 4!)
            for (int dl = 0; dl < 3; ++dl) {
                std::string dp = "dspark.layers." + std::to_string(dl);
                mtl::Dispatch d;
                d.barrier = (dl == 0);
                d.p = &p_dsp_mix; d.grid[0] = (uint32_t)M; d.tg[0] = 256;
                d.args = {mtl::Arg::B(b_taps4), mod->dw("dspark.fuse_weight"), mod->dw(dp + ".dflare_norm.weight"),
                          mtl::Arg::B(b_in3, (size_t)dl * M_stride * 4), mtl::Arg::V(dl), mtl::Arg::V(M)};
                ds.push_back(std::move(d));
            }
            {
                int row3 = 3;
                mtl::Dispatch d;
                d.barrier = false;
                d.p = &p_dsp_mix; d.grid[0] = (uint32_t)M; d.tg[0] = 256;
                d.args = {mtl::Arg::B(b_taps4), mod->dw("dspark.fuse_weight"),
                          mod->dw("dspark.markov_head.dflare_norm.weight"),
                          mtl::Arg::B(dsp_frnn_tmp), mtl::Arg::V(row3), mtl::Arg::V(M)};
                ds.push_back(std::move(d));
            }
            for (int dl = 0; dl < 3; ++dl) {
                std::string dp = "dspark.layers." + std::to_string(dl);
                mtl::Arg mx = mtl::Arg::B(b_in3, (size_t)dl * M_stride * 4);
                push_dspark_linear(ds, dp + ".self_attn.k_proj_ctx.weight", mx, mtl::Arg::B(b_k_raw), M, true);
                push_dspark_linear(ds, dp + ".self_attn.v_proj_ctx.weight", mx, mtl::Arg::B(b_v_raw), M, false);
                if (is_tree) {
                    mtl::Dispatch d;
                    d.p = &p_dsp_ctx_kv_tree; d.grid[0] = (uint32_t)M; d.grid[1] = 8; d.tg[0] = 128;
                    d.args = {mtl::Arg::B(b_k_raw), mtl::Arg::B(b_v_raw), mod->dw(dp + ".self_attn.k_norm_ctx.weight"),
                              mtl::Arg::B(dsp_tree_k[dl]), mtl::Arg::B(dsp_tree_v[dl]),
                              mtl::Arg::B(b_pos), mtl::Arg::V(c.dspark_rope_theta)};
                    ds.push_back(std::move(d));
                } else {
                    mtl::Dispatch d;
                    d.p = &p_dsp_ctx_kv; d.grid[0] = (uint32_t)M; d.grid[1] = 8; d.tg[0] = 128;
                    d.args = {mtl::Arg::B(b_k_raw), mtl::Arg::B(b_v_raw), mod->dw(dp + ".self_attn.k_norm_ctx.weight"),
                              mtl::Arg::B(dsp_ctx_k[dl]), mtl::Arg::B(dsp_ctx_v[dl]),
                              mtl::Arg::B(b_slot_ids), mtl::Arg::B(b_pos),
                              mtl::Arg::V(dsp_kv_stride[dl]), mtl::Arg::V(c.dspark_rope_theta)};
                    ds.push_back(std::move(d));
                }
            }
        }

        // 7. Unembed + softcap(30.0) + argmax (fused unembed+argmax when logits_out == nullptr & n_lg == 1!)
        int n_lg = 0;
        if (step.compute_logits) {
            const auto& uti = mod->man.get("model.llm.unembed.weight");
            if (step.logits_last_only_idx >= 0) {
                n_lg = 1;
                const mtl::Arg h_arg = mtl::Arg::B(b_h_norm, (size_t)step.logits_last_only_idx * D * 4);
                if (!logits_out && argmax_out && (uti.fmt == FMT_Q8ROW || uti.fmt == FMT_BF16 || uti.fmt == FMT_S6)) {
                    const int V = vn;
                    const int rpt = (uti.fmt == FMT_S6) ? 16 : 32;
                    const int nparts = (V + rpt - 1) / rpt;
                    std::memset(bd_tk_fin.ptr, 1, sizeof(int));   // one logits row: its finite flag
                    mtl::Dispatch du;
                    du.p = (uti.fmt == FMT_Q8ROW) ? &p_unemb_argmax_q8
                         : (uti.fmt == FMT_BF16)  ? &p_unemb_argmax_bf16 : &p_unemb_argmax_sk6;
                    du.grid[0] = (uint32_t)nparts; du.tg[0] = 256;
                    du.args = {mod->tw("model.llm.unembed.weight"), h_arg,
                               mtl::Arg::B(bd_part_val), mtl::Arg::B(bd_part_idx),
                               mtl::Arg::V(V), mtl::Arg::V(D), mtl::Arg::B(bd_tk_fin)};
                    ds.push_back(std::move(du));
                    mtl::Dispatch dr;
                    dr.p = &p_argmax_part; dr.grid[0] = 1; dr.tg[0] = 256;
                    dr.args = {mtl::Arg::B(bd_part_val), mtl::Arg::B(bd_part_idx),
                               mtl::Arg::B(b_argmax), mtl::Arg::V(nparts)};
                    ds.push_back(std::move(dr));
                } else {
                    push_trunk_linear(ds, "model.llm.unembed.weight", h_arg, mtl::Arg::B(b_logits), 1, vn);
                    if (logits_out) {
                        int tot = vn;
                        mtl::Dispatch d;
                        d.p = &p_softcap; d.grid[0] = (uint32_t)((tot + 255) / 256); d.tg[0] = 256;
                        d.args = {mtl::Arg::B(b_logits), mtl::Arg::V(tot), mtl::Arg::V(c.logit_softcap)};
                        ds.push_back(std::move(d));
                    }
                    if (argmax_out) {
                        mtl::Dispatch d;
                        d.p = &p_argmax_prob; d.grid[0] = 1; d.tg[0] = 256;
                        d.args = {mtl::Arg::B(b_logits), mtl::Arg::B(b_argmax), mtl::Arg::B(b_argmax_p),
                                  mtl::Arg::V(vn), mtl::Arg::V(c.logit_softcap)};
                        ds.push_back(std::move(d));
                    }
                }
            } else {
                n_lg = std::min(M, 64);
                // Logits for chosen rows only (a batch of M > 64 rows with several requests ending their prompt in it: the rows to
                // read are scattered, and the first 64 rows are not them): copy them next to each other first.
                const bool gather_rows = !step.logits_rows.empty();
                if (gather_rows) {
                    n_lg = (int)step.logits_rows.size();
                    for (int j = 0; j < n_lg; ++j) {
                        mtl::Dispatch dg;
                        dg.p = &p_copy_f32;
                        dg.barrier = (j == 0);
                        dg.grid[0] = (uint32_t)((D + 255) / 256); dg.tg[0] = 256;
                        dg.args = {mtl::Arg::B(b_h_norm, (size_t)step.logits_rows[j] * D * 4), mtl::Arg::B(b_h_gather, (size_t)j * D * 4),
                                   mtl::Arg::V((int)D)};
                        ds.push_back(std::move(dg));
                    }
                }
                const mtl::Buffer& h_src = gather_rows ? b_h_gather : b_h_norm;
                if (!logits_out && argmax_out && n_lg == 1 &&(uti.fmt == FMT_Q8ROW || uti.fmt == FMT_BF16 || uti.fmt == FMT_S6)) {
                    const int V = vn;
                    const int rpt = (uti.fmt == FMT_S6) ? 16 : 32;
                    const int nparts = (V + rpt - 1) / rpt;
                    std::memset(bd_tk_fin.ptr, 1, sizeof(int));   // one logits row: its finite flag
                    mtl::Dispatch du;
                    du.p = (uti.fmt == FMT_Q8ROW) ? &p_unemb_argmax_q8
                         : (uti.fmt == FMT_BF16)  ? &p_unemb_argmax_bf16 : &p_unemb_argmax_sk6;
                    du.grid[0] = (uint32_t)nparts; du.tg[0] = 256;
                    du.args = {mod->tw("model.llm.unembed.weight"), mtl::Arg::B(h_src),
                               mtl::Arg::B(bd_part_val), mtl::Arg::B(bd_part_idx),
                               mtl::Arg::V(V), mtl::Arg::V(D), mtl::Arg::B(bd_tk_fin)};
                    ds.push_back(std::move(du));
                    mtl::Dispatch dr;
                    dr.p = &p_argmax_part; dr.grid[0] = 1; dr.tg[0] = 256;
                    dr.args = {mtl::Arg::B(bd_part_val), mtl::Arg::B(bd_part_idx),
                               mtl::Arg::B(b_argmax), mtl::Arg::V(nparts)};
                    ds.push_back(std::move(dr));
                } else if (!logits_out && argmax_out && n_lg <= 4 && (uti.fmt == FMT_Q8ROW || uti.fmt == FMT_BF16 || uti.fmt == FMT_S6)) {
                    const int V = vn;
                    const int nparts = (V + 15) / 16;
                    std::memset(bd_tk_fin.ptr, 1, (size_t)n_lg * sizeof(int));   // per-row finite flags
                    mtl::Dispatch du;
                    du.p = (uti.fmt == FMT_Q8ROW) ? &p_unemb_argmax_m_q8
                         : (uti.fmt == FMT_BF16)  ? &p_unemb_argmax_m_bf16 : &p_unemb_argmax_m_sk6;
                    du.grid[0] = (uint32_t)nparts; du.tg[0] = 256;
                    du.args = {mod->tw("model.llm.unembed.weight"), mtl::Arg::B(h_src),
                               mtl::Arg::B(bd_part_val), mtl::Arg::B(bd_part_idx),
                               mtl::Arg::V(V), mtl::Arg::V(D), mtl::Arg::V(n_lg), mtl::Arg::V(nparts),
                               mtl::Arg::B(bd_tk_fin)};
                    ds.push_back(std::move(du));
                    mtl::Dispatch dr;
                    dr.p = &p_argmax_part_m; dr.grid[0] = (uint32_t)n_lg; dr.tg[0] = 256;
                    dr.args = {mtl::Arg::B(bd_part_val), mtl::Arg::B(bd_part_idx),
                               mtl::Arg::B(b_argmax), mtl::Arg::V(nparts)};
                    ds.push_back(std::move(dr));
                } else if (step.want_topk && uti.fmt == FMT_S6 && n_lg >= 5 && n_lg <= 16) {
                    static bool logged_fused = false;
                    if (!logged_fused) { std::fprintf(stderr, "[ink] fused unembed+topk active (n_lg=%d)\n", n_lg); logged_fused = true; }
                    const size_t ds_mark = ds.size();
                    // FUSED unembed+topk: weights pass identically to mm8 below (bit-identical GEMM), but the
                    // [M,V] logits are never written - per-tile sorted top-128 keys go to bd_tk_part and the
                    // merge tree reduces them in-graph. Final keys land in bd_fk_out, one row per n_lg row.
                    if (!ensure_fused_topk()) { err = "no memory for fused topk scratch"; return false; }
                    std::memset(bd_tk_fin.ptr, 1, (size_t)n_lg * sizeof(int));   // per-row finite flags (#879)
                    const int V = vn;
                    const int n_tiles = (V + 63) / 64;
                    for (int m0 = 0; m0 < n_lg; m0 += 8) {
                        const int mm = std::min(8, n_lg - m0);
                        mtl::Dispatch du;
                        du.p = &p_unemb_topk_sk6_mm8;
                        du.grid[0] = (uint32_t)n_tiles;
                        du.tg[0] = 256;
                        du.args = {mod->tw("model.llm.unembed.weight"),
                                   mtl::Arg::B(h_src, (size_t)m0 * D * 4),
                                   mtl::Arg::B(bd_tk_part),
                                   mtl::Arg::V(V), mtl::Arg::V(D), mtl::Arg::V(mm), mtl::Arg::V(m0),
                                   mtl::Arg::B(bd_tk_fin)};
                        ds.push_back(std::move(du));
                    }
                    // merge tree: n_tiles -> ceil(/16) -> ... -> 1, ping-ponging bd_fk_a/bd_fk_b, final copy to bd_fk_out
                    int lists = n_tiles;
                    mtl::Buffer* in = &bd_tk_part;
                    mtl::Buffer* outp = &bd_fk_a;
                    while (lists > 1) {
                        const int groups = (lists + 15) / 16;
                        mtl::Dispatch dm;
                        dm.p = &p_unemb_topk_merge;
                        // every level MUST barrier: ping-pong in/out are the same buffers each pass,
                        // and without the barrier a later level reads/writes while an earlier level is
                        // still writing (concurrent encoder) - observed: row0's first 8 groups of fk_a
                        // silently dropped (raced with the level-3 write into the same region).
                        dm.grid[0] = (uint32_t)groups; dm.grid[1] = (uint32_t)n_lg;
                        dm.tg[0] = 256;
                        dm.args = {mtl::Arg::B(*in), mtl::Arg::B(*outp),
                                   mtl::Arg::V(lists), mtl::Arg::V(16), mtl::Arg::V(groups)};
                        ds.push_back(std::move(dm));
                        lists = groups;
                        in = outp;
                        outp = (outp == &bd_fk_a) ? &bd_fk_b : &bd_fk_a;
                    }
                    if (in != &bd_fk_out) {
                        mtl::Dispatch dc;
                        dc.p = &p_unemb_topk_merge;
                        dc.grid[0] = 1; dc.grid[1] = (uint32_t)n_lg;
                        dc.tg[0] = 256;
                        dc.args = {mtl::Arg::B(*in), mtl::Arg::B(bd_fk_out),
                                   mtl::Arg::V(1), mtl::Arg::V(1), mtl::Arg::V(1)};
                        ds.push_back(std::move(dc));
                    }
                    static bool dbg_fused = std::getenv("INK_TOPK_DEBUG") != nullptr;
                    if (dbg_fused) {
                        int nm = 0;
                        for (size_t di = ds_mark; di < ds.size(); ++di) {
                            const char* nm0 = ds[di].p ? ds[di].p->name.c_str() : "?";
                            if (std::string(nm0).find("topk") != std::string::npos) ++nm;
                        }
                        std::fprintf(stderr, "[ink TOPKDBG] fused block: %zu dispatches, %d topk, ds_size=%zu in=%s\n",
                                     ds.size() - ds_mark, nm, ds.size(), in == &bd_fk_out ? "out" : (in == &bd_fk_a ? "a" : "b"));
                    }
                } else {
                    // For M=5..8 S6_K unembed, use mm8 (1.56 ms vs 2.60 ms mv!); for M=9..16 S6_K, split into two mm8 calls (3.1 ms vs 5.25 ms!)
                    if (uti.fmt == FMT_S6 && n_lg >= 5 && n_lg <= 16) {
                        for (int m0 = 0; m0 < n_lg; m0 += 8) {
                            const int mm = std::min(8, n_lg - m0);
                            mtl::Dispatch du;
                            du.p = &p_lin_sk6_mm8;
                            du.grid[0] = (uint32_t)((vn + 63) / 64);
                            du.tg[0] = 256;
                            du.args = {mod->tw("model.llm.unembed.weight"),
                                       mtl::Arg::B(h_src, (size_t)m0 * D * 4),
                                       mtl::Arg::B(b_logits, (size_t)m0 * vn * 4),
                                       mtl::Arg::V(vn), mtl::Arg::V(D), mtl::Arg::V(mm)};
                            ds.push_back(std::move(du));
                        }
                    } else {
                        push_trunk_linear(ds, "model.llm.unembed.weight", mtl::Arg::B(h_src), mtl::Arg::B(b_logits),
                                          n_lg, vn);
                    }
                    if (logits_out) {
                        int tot = n_lg * vn;
                        mtl::Dispatch d;
                        d.p = &p_softcap; d.grid[0] = (uint32_t)((tot + 255) / 256); d.tg[0] = 256;
                        d.args = {mtl::Arg::B(b_logits), mtl::Arg::V(tot), mtl::Arg::V(c.logit_softcap)};
                        ds.push_back(std::move(d));
                    }
                    if (argmax_out) {
                        mtl::Dispatch d;
                        d.p = &p_argmax_prob; d.grid[0] = (uint32_t)n_lg; d.tg[0] = 256;
                        d.args = {mtl::Arg::B(b_logits), mtl::Arg::B(b_argmax), mtl::Arg::B(b_argmax_p),
                                  mtl::Arg::V(vn), mtl::Arg::V(c.logit_softcap)};
                        ds.push_back(std::move(d));
                    }
                }
            }
        }

        // Execute ALL 48 visits in ONE Metal command buffer!
        ink2::tl::mark_enc_end(tlf);
        // INK_TIMELINE's legacy presence-gated stderr segment profiler keeps its exact
        // pre-instrumentation activation (see ink_timeline.h value semantics): in JSONL
        // mode it is suppressed because the seg run restructures the tree-verify command
        // buffer and would perturb the sync-bubble measurement itself.
        static const bool timeline = ink2::tl::legacy_stderr_mode();
        if (timeline && M >= 2 && M <= 32 && step.compute_logits) {
            // Per-barrier segment completion timing in ONE command buffer: segprof semantics without the crash:
            // the callback only timestamps; heavy analysis after completion.
            std::vector<int> cuts;
            for (size_t di = 1; di < ds.size(); ++di) if (ds[di].barrier) cuts.push_back((int)di);
            struct PCtx { std::vector<double> ts; };
            PCtx pc;
            auto cbfn = [](void* u, int s) {
                struct timespec tp; clock_gettime(CLOCK_MONOTONIC, &tp);
                ((PCtx*)u)->ts.push_back(tp.tv_sec + tp.tv_nsec * 1e-9);
            };
            struct timespec t0s; clock_gettime(CLOCK_MONOTONIC, &t0s);
            const double t0 = t0s.tv_sec + t0s.tv_nsec * 1e-9;
            const double gpu = tl_run_graph_seg(ds, cuts, cbfn, &pc) * 1e3;
            last_gpu_ms = gpu;
            // attribute each segment's duration to its FIRST pipeline, aggregate globally per pipeline
            static std::unordered_map<std::string, std::pair<double, long>> agg;
            static long nt = 0;
            for (size_t s = 0; s < pc.ts.size(); ++s) {
                const double prev = (s == 0) ? t0 : pc.ts[s - 1];
                const double dur = (pc.ts[s] - prev) * 1e3;
                const size_t di = (size_t)cuts[s];
                const char* nm0 = (di < ds.size() && ds[di].p) ? ds[di].p->name.c_str() : "?";
                std::string key = std::string(is_tree ? "T" : "L") + std::to_string(M) + ":" + nm0;
                auto& a = agg[key];
                a.first += dur; ++a.second;
            }
            if (++nt % 8 == 0) {
                std::vector<std::pair<double, std::string>> rows;
                double tot = 0;
                for (auto& [k, v] : agg) { rows.push_back({v.first / v.second, k}); tot += v.first / v.second; }
                std::sort(rows.rbegin(), rows.rend());
                std::fprintf(stderr, "[ink TIMELINE] tree pass segment ms (total ~%.1fms, n=%ld passes):\n", tot, nt);
                for (size_t i = 0; i < std::min<size_t>(16, rows.size()); ++i)
                    std::fprintf(stderr, "  %7.3f  %s (x%ld/pass)\n", rows[i].first, rows[i].second.c_str(), agg[rows[i].second].second / nt);
            }
        } else if (ink2::tl::legacy_stderr_mode() && prof_marks.empty()) {
            // mark first occurrence of key pipelines + section transitions
            const char* keys[] = {
                "ink_embed_q8row", "ink_relpos_sink_gqa_splitk", "ink_relpos_tree_gqa_splitk",
                "ink_relpos_gqa_splitk_red", "ink_moe_gu_sk23", "ink_moe_dn_sk23", "ink_moe_red8_sconv_add",
                "ink_sconv4_mlp_add_tree", "ink_ctrl_gf_64", "ink_router_topk8_plan_m1", "ink_router_topk8",
                "ink_linear_q8row_mv1", "ink_linear_q8row_mv", "ink_linear_q8row_mm8", "ink_linear_bf16_mv",
                "ink_unembed_argmax_sk6", "ink_unembed_argmax_m_sk6", "ink_attnproj_fused_mv1",
                "ink_attnproj_fused_mv",
                "ink_linear_f32", "ink_linear_sk_mv_6", "ink_kv_store_tree_f16"};
            prof_marks.clear();
            for (const char* k : keys) {
                for (size_t di = 0; di < ds.size(); ++di) {
                    if (ds[di].p && ds[di].p->name == k) { prof_marks.push_back({k, di}); break; }
                }
            }
            std::sort(prof_marks.begin(), prof_marks.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
        }
        static double acc_build[9] = {}, acc_rg[9] = {}; static long acc_n[9] = {};
        static const bool no_barr = std::getenv("INK_NOBARR") != nullptr;
        if (no_barr) for (auto& d : ds) d.barrier = false;
        const double tp_t1 = tprof ? mtl::now_s() : 0.0;
        static const bool segprof = std::getenv("INK_SEGPROF") != nullptr;
        if (timeline && M >= 2 && M <= 32 && step.compute_logits) {
            // already executed via run_graph_seg above
        } else if (segprof && step.M >= 2) {
            // Per-barrier segment completion timing in ONE command buffer via the shared-event
            // handshake (run_graph_seg).  Gated to M>=2: M=1 decode cut into per-buffer pieces
            // returns phantom GPU timestamps on this GPU family (30-50s per segment), so M=1
            // per-visit attribution stays with INK_TIMELINE on verify steps + the traffic model.
            // Rebuilt per step: batch shapes vary (chunked prefill, mixed decode+prefill,
            // the final partial chunk, spec-verify rows), so the dispatch count varies.
            // The original built-once static list carried the FIRST batch's cut positions
            // into every later batch; any batch with fewer dispatches than the first had
            // run_graph_seg encode out-of-bounds ds entries (SIGSEGV in serve, 4x on
            // 2026-12-02). run_graph_seg now clamps, and this rebuild additionally keeps
            // the segment attribution itself meaningful per batch shape. Rebuild cost is
            // one pass over ~1-2K dispatches, noise next to a GPU forward.
            std::vector<int> cuts;
            std::vector<std::string> segname;
            int prev_barrier = -1;
            for (size_t di = 0; di < ds.size(); ++di) {
                if (ds[di].barrier) {
                    if (prev_barrier >= 0) {
                        cuts.push_back((int)di);
                        segname.push_back(ds[prev_barrier].p ? ds[prev_barrier].p->name : "?");
                    }
                    prev_barrier = (int)di;
                }
            }
            struct ProfCtx { std::vector<double> ts; };
            static std::unordered_map<std::string, std::pair<double, long>> agg;
            static long nsteps = 0;
            ProfCtx pc;
            auto cb_fn = [](void* user, int s) {
                auto* pc2 = (ProfCtx*)user;
                struct timespec tp; clock_gettime(CLOCK_MONOTONIC, &tp);
                pc2->ts.push_back(tp.tv_sec + tp.tv_nsec * 1e-9);
            };
            struct timespec tp0; clock_gettime(CLOCK_MONOTONIC, &tp0);
            const double t_base = tp0.tv_sec + tp0.tv_nsec * 1e-9;
            double g = tl_run_graph_seg(ds, cuts, cb_fn, &pc) * 1e3;
            last_gpu_ms = g;
            if ((int)pc.ts.size() == (int)cuts.size()) {
                for (size_t s = 0; s < pc.ts.size(); ++s) {
                    const double prev = (s == 0) ? t_base : pc.ts[s - 1];
                    auto& a = agg[std::to_string(M) + ":" + segname[s]];
                    a.first += (pc.ts[s] - prev) * 1e3;
                    ++a.second;
                }
                ++nsteps;
                if (nsteps % 64 == 0) {
                    std::vector<std::pair<double, std::string>> rows;
                    double tot = 0;
                    for (auto& [k, v] : agg) { rows.push_back({v.first / v.second, k}); tot += v.first / v.second; }
                    std::sort(rows.rbegin(), rows.rend());
                    std::fprintf(stderr, "[ink SEGPROF] per-step ms by first-pipeline of segment (total %.2fms, n=%ld):\n", tot, nsteps);
                    for (size_t i = 0; i < std::min<size_t>(20, rows.size()); ++i)
                        std::fprintf(stderr, "  %7.3f ms  %s\n", rows[i].first, rows[i].second.c_str());
                }
            }
        } else if (ee_ok) {
            // Early-exit segmented run: [0, cut1) -> host read -> maybe [cut1, cut2) -> host read
            // -> [last_cut, epi) -> [epi, end). Skipped segments are never encoded.
            double gpu = 0.0;
            ++ee_total;
            int fired_at = -1;
            const bool ee_probe_now = ee_probe;
            auto ee_log = [&](int pass_1based) {
                if (!ee_probe_now) return;
                const int pos0 = step.pos.empty() ? 0 : step.pos[0];
                const int tok0 = step.tok_ids.empty() ? 0 : step.tok_ids[0];
                std::fprintf(ee_probe_fp, "{\"pos\":%d,\"tok\":%d,\"pass\":\"pass%d\",\"pre_argmax\":%d,\"pre_prob\":%.6f}\n",
                             pos0, tok0, pass_1based, b_argmax.as<int32_t>()[0], b_argmax_p.as<float>()[0]);
            };
            gpu += tl_run_graph_range(ds, 0, (size_t)ee_cuts[0]);
            ++ee_passes_run;
            ee_log(1);
            if (!ee_probe_now && b_argmax_p.as<float>()[0] >= ee_tau) {
                fired_at = 1;
            } else {
                for (size_t ci = 1; ci < ee_cuts.size(); ++ci) {
                    gpu += tl_run_graph_range(ds, (size_t)ee_cuts[ci - 1], (size_t)ee_cuts[ci]);
                    ++ee_passes_run;
                    ee_log((int)ci + 1);
                    if (!ee_probe_now && b_argmax_p.as<float>()[0] >= ee_tau) { fired_at = (int)ci + 1; break; }
                }
            }
            if (fired_at < 0) {
                gpu += tl_run_graph_range(ds, (size_t)ee_cuts.back(), ee_epilogue_start);
                ++ee_passes_run;
            } else {
                ++ee_fired;
            }
            gpu += tl_run_graph_range(ds, ee_epilogue_start, ds.size());
            if (ee_probe_now) {
                const int pos0 = step.pos.empty() ? 0 : step.pos[0];
                const int tok0 = step.tok_ids.empty() ? 0 : step.tok_ids[0];
                std::fprintf(ee_probe_fp, "{\"pos\":%d,\"tok\":%d,\"pass\":\"final\",\"pre_argmax\":%d,\"pre_prob\":%.6f}\n",
                             pos0, tok0, b_argmax.as<int32_t>()[0], b_argmax_p.as<float>()[0]);
                std::fflush(ee_probe_fp);
            }
            last_gpu_ms = gpu * 1e3;
        } else {
            last_gpu_ms = tl_run_graph(ds) * 1e3;
        }
        if (attn_tap_on) {
            static long tap_seq = 0;
            static bool tap_meta_done = false;
            const std::string dd = attn_tap_dir_env ? std::string(attn_tap_dir_env) : std::string("attn_tap_out");
            std::error_code ec;
            std::filesystem::create_directories(dd, ec);
            const int ring = swa_ring;
            const size_t row_stride = (size_t)c.n_head * (size_t)ring;
            if (!tap_meta_done) {
                tap_meta_done = true;
                std::string mp = dd + "/attn_tap_meta.json";
                FILE* mf = std::fopen(mp.c_str(), "w");
                if (mf) {
                    std::fprintf(mf, "{\"format\":1,\"n_head\":%d,\"ring\":%d,\"row_cap\":%d,\"dtype\":\"float32\",\"index\":\"ring_slot (pos %% ring)\",\"targets\":[",
                                 c.n_head, ring, kTapRowCap);
                    for (int ti = 0; ti < n_tap_targets; ++ti) {
                        const int v = tap_visit_list[ti];
                        const int ip = c.phys_for_visit(v);
                        const int ncore = c.core_end - c.core_start;
                        int pass_idx = 0;
                        if (v >= c.core_start && v < c.core_start + c.num_passes * ncore)
                            pass_idx = (v - c.core_start) / ncore;
                        std::fprintf(mf, "%s{\"visit\":%d,\"pass\":%d,\"phys_layer\":%d,\"is_swa\":%d,\"kv_stride\":%d}",
                                     ti ? "," : "", v, pass_idx, ip, c.is_swa[ip] ? 1 : 0, visit_kv_stride[v]);
                    }
                    std::fprintf(mf, "]}\n");
                    std::fclose(mf);
                }
            }
            for (int ti = 0; ti < n_tap_targets; ++ti) {
                const int v = tap_visit_list[ti];
                const int ip = c.phys_for_visit(v);
                const int ncore = c.core_end - c.core_start;
                int pass_idx = 0;
                if (v >= c.core_start && v < c.core_start + c.num_passes * ncore)
                    pass_idx = (v - c.core_start) / ncore;
                std::string fp = dd + "/attn_tap_v" + std::to_string(v) + ".bin";
                FILE* f = std::fopen(fp.c_str(), "ab");
                if (!f) continue;
                int32_t hdr[16] = {};
                hdr[0] = 0x41545031;   // 'ATP1'
                hdr[1] = 1;            // version
                hdr[2] = v;
                hdr[3] = pass_idx;
                hdr[4] = ip;
                hdr[5] = c.is_swa[ip] ? 1 : 0;
                hdr[6] = (int32_t)tap_seq;
                hdr[7] = M;
                hdr[8] = c.n_head;
                hdr[9] = ring;
                std::fwrite(hdr, 4, 16, f);
                std::fwrite(step.pos.data(), 4, (size_t)M, f);
                std::fwrite(step.tok_ids.data(), 4, (size_t)M, f);
                const float* probs = b_attn_tap.as<float>() + (size_t)ti * kTapRowCap * row_stride;
                const float* sinks = b_attn_tap_sink.as<float>() + (size_t)ti * kTapRowCap * c.n_head;
                for (int m = 0; m < M; ++m) {
                    std::fwrite(probs + (size_t)m * row_stride, 4, row_stride, f);
                }
                for (int m = 0; m < M; ++m) {
                    std::fwrite(sinks + (size_t)m * c.n_head, 4, (size_t)c.n_head, f);
                }
                std::fclose(f);
            }
            ++tap_seq;
        }
        if (std::getenv("INK_FUSE_DEBUG")) {
            const uint32_t* dd = b_moe_done.as<uint32_t>();
            const uint32_t* mm = b_moe_meta.as<uint32_t>();
            std::fprintf(stderr, "[FUSEDBG] meta0=%u ticket=%u parked=%u drained=%u self=%u done:",
                         mm[0], dd[128], dd[129], dd[130], dd[131]);
            for (int e = 0; e < 8; ++e) std::fprintf(stderr, " %u", dd[e]);
            std::fprintf(stderr, "\n");
        }
        if (const char* pl = std::getenv("INK_PASSLOG")) {
            static FILE* fp = nullptr;
            if (!fp) fp = std::fopen(pl, "w");
            if (fp) {
                static long seq = 0;
                std::fprintf(fp, "%ld,%d,%d,%d,%.3f\n", ++seq, M, is_tree ? 1 : 0,
                             step.compute_logits ? 1 : 0, last_gpu_ms);
                std::fflush(fp);
            }
        }
        if (tprof) {
            const double tp_t2 = mtl::now_s();
            int mi = M < 1 ? 1 : (M > 8 ? 8 : M);
            acc_build[mi] += (tp_t1 - tp_t0) * 1e3;
            acc_rg[mi] += (tp_t2 - tp_t1) * 1e3;
            if (is_tree && M <= 8) {
                static double tb = 0, tw = 0; static long tn = 0;
                tb += (tp_t1 - tp_t0) * 1e3; tw += (tp_t2 - tp_t1) * 1e3;
                if (++tn % 16 == 0) std::fprintf(stderr, "[ink TPROF] TREE M%d n=%ld build=%.2f rgwall=%.2f\n", M, tn, tb / tn, tw / tn);
            }
            if (++acc_n[mi] % 32 == 0) {
                std::string ln;
                for (int m = 1; m <= 8; ++m) {
                    if (!acc_n[m]) continue;
                    char bf[128];
                    std::snprintf(bf, sizeof bf, "M%d(n=%ld build=%.2f rgwall=%.2f) ", m, acc_n[m], acc_build[m] / acc_n[m], acc_rg[m] / acc_n[m]);
                    ln += bf;
                }
                std::fprintf(stderr, "[ink TPROF] %s\n", ln.c_str());
            }
        }
        if (std::getenv("INK_DCOUNT") && step.M == 1) {
            static bool printed = false;
            if (!printed) {
                printed = true;
                std::unordered_map<const mtl::Pipeline*, int> cnt;
                int nbarr = 0;
                for (const auto& d : ds) { cnt[d.p]++; if (d.barrier) ++nbarr; }
                std::vector<std::pair<int, const mtl::Pipeline*>> rows;
                for (const auto& [k, v] : cnt) rows.push_back({v, k});
                std::sort(rows.rbegin(), rows.rend());
                std::fprintf(stderr, "[ink DCOUNT] %zu dispatches, %d with barrier, %zu distinct pipelines:\n",
                             ds.size(), nbarr, cnt.size());
                for (const auto& [n, p] : rows) {
                    std::fprintf(stderr, "  %4d x %s\n", n, p ? p->name.c_str() : "?");
                }
            }
        }
        if (tapdump_fp) {
            for (int row=0; row<M; ++row) {
                // slot tagging (2026-12-05): parallel slots interleave rows in one stream,
                // and untagged rows made sequence reconstruction impossible (the pos-rewind
                // invariant only holds PER SLOT — harvest gsm8k_n300/math500_n200 proved it:
                // 65971 phantom fragments, 0 windows). Encode slot in bits 24-31 of the
                // pos field: positions stay under 2^24 (16.7M >> 8K ctx), row byte layout
                // unchanged, old single-slot streams decode as slot 0 identically.
                const int pos=(step.pos[row] & 0xFFFFFF) | ((step.slot_ids[row] & 0xFF) << 24);
                const int32_t tok = step.tok_ids[row];
                std::fwrite(&pos, sizeof(int), 1, tapdump_fp);
                std::fwrite(&tok, sizeof(int32_t), 1, tapdump_fp);
                for (int layer=0; layer<4; ++layer)
                    std::fwrite(b_taps4.as<float>()+(layer*M+row)*D, sizeof(float), D, tapdump_fp);
            }
            std::fflush(tapdump_fp);
        }
        if (htap_on) {
            for (int row=0; row<M; ++row) {
                const int pos=step.pos[row];
                const int32_t tok = step.tok_ids[row];
                // tag == b_htap slot. Legacy mode slot == tap index (0..3, bitwise identical
                // to before); sweep mode (INK_TAP_VISITS) extra taps live in slots 8..19 and
                // the .sweepmeta.json sidecar maps tags to visit ids.
                // INK_HTAP_PARALLEL slot tagging (2026-12-05): same bits 24-31 encoding as
                // INK_TAPDUMP — parallel collection interleaves slots in one stream and the
                // pos-rewind invariant only holds per slot. Applied only in parallel mode:
                // solo legacy captures keep untagged pos bit-for-bit.
                const int posw = htap_parallel ? ((pos & 0xFFFFFF) | ((step.slot_ids[row] & 0xFF) << 24)) : pos;
                for (int ti = 0; ti < (int)htap_eff_slots.size() && ti < 20; ++ti) {
                    const int sloti = htap_eff_slots[ti];
                    std::fwrite(&posw, sizeof(int), 1, htap_fp);
                    std::fwrite(&tok, sizeof(int32_t), 1, htap_fp);
                    std::fwrite(&sloti, sizeof(int), 1, htap_fp);
                    std::fwrite(b_htap.as<float>()+(sloti*M+row)*D, sizeof(float), D, htap_fp);
                }
                // pass-exit rows: tags 4,5,6 = end-of-pass-0/1/2 b_cur (true pass outputs).
                // Only rows for passes actually EXECUTED this step are meaningful; steps running
                // fewer passes (pass_override/ee/prefill-reduced) leave stale data in the slots
                // of skipped passes. Consumers must filter pe < num_passes_eff (written as the
                // pass count in effect; fixed-3-pass decode writes all three valid rows).
                const int pe_valid = num_passes_eff < 3 ? num_passes_eff : 3;
                for (int pe = 0; pe < pe_valid; ++pe) {
                    const int petag = 4 + pe;
                    std::fwrite(&posw, sizeof(int), 1, htap_fp);
                    std::fwrite(&tok, sizeof(int32_t), 1, htap_fp);
                    std::fwrite(&petag, sizeof(int), 1, htap_fp);
                    std::fwrite(b_htap.as<float>()+((4+pe)*M+row)*D, sizeof(float), D, htap_fp);
                }
            }
            std::fflush(htap_fp);
        }
        if (qkvtap_on) {
            // Meta sidecar (once): format version, dims, and the visit->(pass,phys_layer) table so
            // analysis never has to guess config constants. Visits not executed this step are zero
            // in the record; the step's executed pass count is implied by the harness (fixed-3-pass
            // decode runs all 48 visits; early-exit runs are a non-default config).
            static bool qkv_meta_done = false;
            if (!qkv_meta_done) {
                qkv_meta_done = true;
                std::string mp = std::string(qkvtap_path_env ? qkvtap_path_env : "qkvtap.bin") + ".meta.json";
                FILE* mf = std::fopen(mp.c_str(), "w");
                if (mf) {
                    const int ncore = c.core_end - c.core_start;
                    std::fprintf(mf, "{\"format\":1,\"magic\":\"QKVT\",\"dtype\":\"float32\",\"tap\":\"raw projection outputs, pre-sconv pre-clip pre-norm\",\"dims\":{\"q\":%d,\"kv\":%d,\"visit_stride\":%d},\"n_visits\":%d,\"core_start\":%d,\"core_end\":%d,\"num_passes\":%d,\"visits\":[",
                                 qkvtap_qd, qkvtap_kvd, qkvtap_stride, c.n_visits, c.core_start, c.core_end, c.num_passes);
                    for (int v = 0; v < c.n_visits; ++v) {
                        const int ip = c.phys_for_visit(v);
                        int pass_idx = 0;
                        if (v >= c.core_start && v < c.core_start + c.num_passes * ncore)
                            pass_idx = (v - c.core_start) / ncore;
                        std::fprintf(mf, "%s{\"visit\":%d,\"pass\":%d,\"phys_layer\":%d,\"is_swa\":%d}",
                                     v ? "," : "", v, pass_idx, ip, c.is_swa[ip] ? 1 : 0);
                    }
                    std::fprintf(mf, "]}\n");
                    std::fclose(mf);
                }
            }
            const int pos = step.pos[0];
            const int32_t tok = step.tok_ids[0];
            int32_t hdr[8] = {};
            hdr[0] = 0x514B5654;   // 'QKVT'
            hdr[1] = 1;            // format version
            hdr[2] = pos;
            hdr[3] = tok;
            hdr[4] = c.n_visits;
            hdr[5] = qkvtap_stride;
            std::fwrite(hdr, 4, 8, qkvtap_fp);
            std::fwrite(b_qkvtap.as<float>(), sizeof(float), (size_t)c.n_visits * qkvtap_stride, qkvtap_fp);
            std::fflush(qkvtap_fp);
        }
        if (actcap_on) {
            // INK_ACTCAP step record: hdr[8] + n_visits * actcap_stride fp32.
            // Meta sidecar written once, same visit->(pass,phys_layer) table semantics
            // as QKVT; visits not executed this step carry stale/zero bytes and consumers
            // must rely on the executed-pass count exactly like the QKV tap.
            static bool actcap_meta_done = false;
            if (!actcap_meta_done) {
                actcap_meta_done = true;
                std::string mp = std::string(actcap_path_env ? actcap_path_env : "actcap.bin") + ".meta.json";
                FILE* mf = std::fopen(mp.c_str(), "w");
                if (mf) {
                    const int ncore = c.core_end - c.core_start;
                    std::fprintf(mf, "{\"format\":1,\"magic\":\"ACTC\",\"dtype\":\"float32\",\"tap\":\"final normalized attention-projection inputs (b_in3 rows, post all norm writers, pre-projection)\",\"dims\":{\"slots\":3,\"D\":%d,\"visit_stride\":%d},\"n_visits\":%d,\"core_start\":%d,\"core_end\":%d,\"num_passes\":%d,\"swa_shared_slot0\":\"for is_swa=1 layers with !has_msgs the q/k/v inputs are identical bytes in slot 0; slots 1/2 are duplicates — dedup offline\",\"visits\":[",
                                 D, actcap_stride, c.n_visits, c.core_start, c.core_end, c.num_passes);
                    for (int v = 0; v < c.n_visits; ++v) {
                        const int ip = c.phys_for_visit(v);
                        int pass_idx = 0;
                        if (v >= c.core_start && v < c.core_start + c.num_passes * ncore)
                            pass_idx = (v - c.core_start) / ncore;
                        std::fprintf(mf, "%s{\"visit\":%d,\"pass\":%d,\"phys_layer\":%d,\"is_swa\":%d}",
                                     v ? "," : "", v, pass_idx, ip, c.is_swa[ip] ? 1 : 0);
                    }
                    std::fprintf(mf, "]}\n");
                    std::fclose(mf);
                }
            }
            const int pos = step.pos[0];
            const int32_t tok = step.tok_ids[0];
            int32_t hdr[8] = {};
            hdr[0] = 0x41435443;   // 'ACTC'
            hdr[1] = 1;            // format version
            hdr[2] = pos;
            hdr[3] = tok;
            hdr[4] = c.n_visits;
            hdr[5] = actcap_stride;
            std::fwrite(hdr, 4, 8, actcap_fp);
            std::fwrite(b_actcap.as<float>(), sizeof(float), (size_t)c.n_visits * actcap_stride, actcap_fp);
            std::fflush(actcap_fp);
        }
        if (topkdump_on) {
            static bool tk_meta_done = false;
            if (!tk_meta_done) {
                tk_meta_done = true;
                std::string mp = std::string(std::getenv("INK_TOPK_DUMP")) + ".meta.json";
                FILE* mf = std::fopen(mp.c_str(), "w");
                if (mf) {
                    std::fprintf(mf, "{\"format\":3,\"magic\":\"TKD3\",\"dtype\":\"int32\",\"n_visits\":%d,\"top_k\":%d,\"row_stride\":%zu,\"core_start\":%d,\"core_end\":%d,\"num_passes\":%d,\"record_layout\":\"hdr[8], then M int32 pos deltas (pos[m]-pos[0]), then per-visit M rows, row m at visit_offset + m*top_k\"}\n",
                                 c.n_visits, c.top_k, (size_t)max_batch * c.top_k, c.core_start, c.core_end, c.num_passes);
                    std::fclose(mf);
                }
            }
            const int pos = step.pos[0];
            const int32_t tok = step.tok_ids[0];
            int32_t hdr[8] = {};
            hdr[0] = 0x544B4433;   // 'TKD3'
            hdr[1] = 3;
            hdr[2] = pos;
            hdr[3] = tok;
            hdr[4] = c.n_visits;
            hdr[5] = c.top_k;
            hdr[6] = (int32_t)(max_batch * c.top_k);  // per-visit row stride in int32 units
            hdr[7] = M;                               // rows in this step's records
            std::fwrite(hdr, 4, 8, topkdump_fp);
            // v3: exact per-row positions as deltas — chain partial rejects break
            // pos[m] == pos0 + m, so linear reconstruction is a wrong-key assumption.
            {
                int32_t pdelta[16];
                for (int m = 0; m < M; ++m) pdelta[m] = step.pos[m] - pos;
                std::fwrite(pdelta, 4, (size_t)M, topkdump_fp);
            }
            // per-visit: M rows, row m contiguous at visit_base + m*top_k (the trace buffer
            // is filled flat [row][k] by the router copy, so rows 0..M-1 are contiguous here).
            for (int v = 0; v < c.n_visits; ++v) {
                std::fwrite(b_topk_trace.as<int32_t>() + (size_t)v * max_batch * c.top_k,
                            sizeof(int32_t), (size_t)M * c.top_k, topkdump_fp);
            }
            std::fflush(topkdump_fp);
        }
        if (getenv("INK_DFLASH_FD")) {
            for (int row=0; row<M; ++row) {
                auto& history=feature_history[step.slot_ids[row]];
                const int pos=step.pos[row];
                if (history.rows.empty()) {
                    history.rows.resize(size_t(FeatureHistory::capacity)*4*D);
                    history.positions.resize(FeatureHistory::capacity,-1);
                }
                if (pos==0) { history.sent=-1; std::fill(history.positions.begin(),history.positions.end(),-1); }
                const int index=pos%FeatureHistory::capacity;
                history.positions[index]=pos;
                for (int layer=0; layer<4; ++layer)
                    std::memcpy(history.rows.data()+(index*4+layer)*D,b_taps4.as<float>()+(layer*M+row)*D,D*sizeof(float));
            }
        }
        // Update latest f_rnn per slot if taps were captured (tree mode commits via commit_tree_path!)
        // Semantic contract (vendor prepare_context_anchor): dsp_frnn_slot[s] must end each
        // decode iteration holding the target feature row of the LAST COMMITTED INPUT token
        // (pos = apos - 1). This per-row overwrite is the commit channel for every capture
        // batch that is NOT a partially-rejected verify batch:
        //   - plain decode/prefill rows: the slot's last batch row IS its last fed input;
        //   - full-accept verify: chain-tail row nd is the input row of the last accepted
        //     draft token (input of row i is draft_ids[i-1]) — exactly correct, no repair;
        //   - the repair forward (partial accept): its single row feeds the correction
        //     token, which IS apos-1 by the time the next chain is drafted.
        // The stale intermediate values this loop writes for partially-rejected verify rows
        // are corrected after acceptance is known: rollback_slot() restores the exact row
        // from dsp_frnn_tmp[m_star]/the ring replay before any later draft reads the slot
        // (dsp_frnn_tmp rows are batch-row-indexed and survive until the next capture batch).
        if (step.capture_taps && use_dspark && !is_tree) {
            const float* src = dsp_frnn_tmp.as<float>();
            float* dst = dsp_frnn_slot.as<float>();
            for (int m = 0; m < M; ++m) {
                std::memcpy(dst + (size_t)step.slot_ids[m] * D, src + (size_t)m * D, (size_t)D * 4);
            }
        }

        if (step.compute_logits && n_lg > 0) {
            if (logits_out) {
                std::memcpy(logits_out, b_logits.ptr, (size_t)n_lg * vn * sizeof(float));
            }
            if (argmax_out) {
                std::memcpy(argmax_out, b_argmax.ptr, (size_t)n_lg * sizeof(int32_t));
            }
            if (prob_out) {
                std::memcpy(prob_out, b_argmax_p.ptr, (size_t)n_lg * sizeof(float));
            }
        }
        if (trace_experts && step.M >= 2 && step.M <= 8 && step.compute_logits) {
            // Within-batch overlap: fraction of distinct experts vs 8*M slots per visit (loop core visits only)
            static long nb = 0;
            static double sum_ratio = 0, sum_n = 0;
            ++nb;
            const int32_t* tr = b_topk_trace.as<int32_t>();
            const int stride = max_batch * c.top_k;
            double this_n = 0, this_distinct = 0;
            for (int v = 6; v < 42; ++v) {
                int seen[128] = {};
                int nd = 0;
                for (int m = 0; m < step.M; ++m) {
                    const int32_t* row = tr + v * stride + m * c.top_k;
                    for (int k = 0; k < c.top_k; ++k) {
                        int e = row[k];
                        if (e >= 0 && e < 128 && !seen[e]) { seen[e] = 1; ++nd; }
                    }
                }
                this_n += step.M * c.top_k;
                this_distinct += nd;
            }
            sum_ratio += this_distinct / this_n;
            ++sum_n;
            if (nb % 16 == 0)
                std::fprintf(stderr, "[ink TRACE-B] verify-batch expert usage: distinct/(8M)=%.3f (n=%ld batches; 1.0=全部独立 0.5=半重复)\n",
                             sum_ratio / sum_n, nb);
            // EcoSpec feasibility: same-position-pair expert overlap across tree slots.
            // For consecutive draft positions (adjacent tree depth) measure how many of the
            // 8 experts are shared per layer - high overlap means cost-aware pruning has
            // little to gain; low overlap means big savings available.
            {
                static double ov_acc = 0; static long ov_n = 0;
                for (int v = 6; v < 42; ++v) {
                    for (int a = 0; a + 1 < step.M; ++a) {
                        int cnt = 0;
                        for (int x = 0; x < 8; ++x)
                            for (int y = 0; y < 8; ++y)
                                if (tr[v * stride + a * c.top_k + x] == tr[v * stride + (a + 1) * c.top_k + y]) ++cnt;
                        ov_acc += cnt / 8.0;
                        ++ov_n;
                    }
                }
                if (nb % 16 == 0 && ov_n > 0)
                    std::fprintf(stderr, "[ink TRACE-C] adjacent-token expert overlap: %.2f/8 (random=0.5; n=%ld pairs)\n",
                                 ov_acc / ov_n, ov_n);
            }
        }
        if (trace_experts && step.M == 1 && step.compute_logits) {
            // Loop passes: visit v = 6 + p_idx*12 + (ip-6) for ip in [6,17], pass p_idx in 0..2.
            // Measure same-(token,physical-layer) expert overlap across passes.
            static long stepn = 0;
            static double acc[3] = {};   // overlap counts for pass pairs (0,1),(0,2),(1,2)
            static double tot = 0;
            ++stepn;
            const int32_t* tr = b_topk_trace.as<int32_t>();
            const size_t tstride = (size_t)max_batch * c.top_k;   // same stride the capture dispatch uses
            for (int li = 0; li < 12; ++li) {
                int v0 = 6 + li, v1 = 18 + li, v2 = 30 + li;
                int cnt[3] = {};
                for (int a = 0; a < 8; ++a) {
                    for (int b = 0; b < 8; ++b) {
                        if (tr[v0 * tstride + a] == tr[v1 * tstride + b]) ++cnt[0];
                        if (tr[v0 * tstride + a] == tr[v2 * tstride + b]) ++cnt[1];
                        if (tr[v1 * tstride + a] == tr[v2 * tstride + b]) ++cnt[2];
                    }
                }
                for (int q = 0; q < 3; ++q) acc[q] += cnt[q];
                tot += 8;
            }
            if (stepn % 32 == 0)
                std::fprintf(stderr, "[ink TRACE] expert overlap/pass-pair: p01=%.2f/8 p02=%.2f/8 p12=%.2f/8 (n=%ld steps, random=0.5)\n",
                             acc[0] / tot, acc[1] / tot, acc[2] / tot, stepn);
        }
        return true;
    }

    // Persistent 100% On-GPU DSpark Block-8 Recurrent Markov Drafting (ONE command buffer, ZERO host sync!)
    // Generates `n_steps` (1..7) draft tokens in out_draft[0..n_steps-1] conditioned on `anchor_tok` at `anchor_pos`!
    int dspark_draft_block8(int slot, int32_t anchor_tok, int anchor_pos, int32_t* out_draft, int n_steps = 7) {
        n_steps = std::max(1, std::min(7, n_steps));
        if (!use_dspark || anchor_pos <= 0 || anchor_pos + n_steps + 1 >= max_ctx) return 0;
        ink2::tl::TlFrame tlf;
        if (ink2::tl::on()) ink2::tl::open(tlf, "draft", n_steps, 0);
        ink2::tl::TlGuard tlg(tlf);
        const auto& c = mod->man.c;
        const int D = c.hidden;

        // Seed tok_chain[0] = anchor_tok, zero Markov RNN state [256]
        bd_tok_chain.as<int32_t>()[0] = anchor_tok;
        std::memset(bd_state.ptr, 0, 256 * sizeof(float));

        // Sampled-chain decision (INK_DSPARK_SAMPLED=1): only when the serve layer noted
        // this slot's request as non-greedy + penalty-free AND the M_eff factored scan is
        // live. Everything else keeps the argmax chain verbatim. The draft RNG stream is
        // independent of the target sampler and reproducible under INK_DSPARK_SAMPLED_SEED.
        bool sampled_chain = false;
        float sampled_alpha = 1.0f;
        if (use_dspark_sampled && slot >= 0 && slot < 64 && draft_note_sample[slot]) {
            if (use_dspark_meff) {
                if (!draft_rng_seeded) {
                    draft_rng_seeded = true;
                    const char* se = std::getenv("INK_DSPARK_SAMPLED_SEED");
                    draft_rng.seed(se ? std::strtoull(se, nullptr, 10) : 20261207ULL);
                }
                static const float beta = [] {
                    const char* e = std::getenv("INK_DSPARK_DRAFT_BETA");
                    return e ? (float)atof(e) : 1.0f;
                }();
                static const float temp_ovr = [] {
                    const char* e = std::getenv("INK_DSPARK_DRAFT_TEMP");
                    return e ? (float)atof(e) : -1.0f;
                }();
                const float td = temp_ovr > 0.0f ? temp_ovr
                    : (draft_note_temp[slot] > 0.0f ? draft_note_temp[slot] : 1.0f);
                sampled_alpha = beta / td;
                sampled_chain = true;
            } else {
                static bool sampled_warned = false;
                if (!sampled_warned) {
                    sampled_warned = true;
                    std::fprintf(stderr, "[ink dspark] INK_DSPARK_SAMPLED requires the M_eff chain path "
                                         "(use_dspark_meff); classic hidden_out path drafts argmax chains "
                                         "(verify falls back to the exact one-hot rule)\n");
                }
            }
        }

        std::vector<mtl::Dispatch> ds;
        ds.reserve(256);

        auto push_copy = [&](const mtl::Arg& src, const mtl::Arg& dst, int n_floats) {
            mtl::Dispatch d;
            d.p = &p_copy_f32;
            d.grid[0] = (uint32_t)((n_floats + 255) / 256); d.tg[0] = 256;
            d.args = {src, dst, mtl::Arg::V(n_floats)};
            ds.push_back(std::move(d));
        };

        // 1. Init Block-8: [rms(embed(anchor_tok)), mask_embed x 7]
        {
            const auto& eti = mod->man.get("model.llm.embed.weight");
            mtl::Dispatch d;
            d.grid[0] = 8; d.tg[0] = 256;
            if (eti.fmt == FMT_BF16) {
                d.p = &p_dsp_init_bf16;
                d.args = {mod->tw("model.llm.embed.weight"), mod->tw("model.llm.embed_norm.weight"),
                          mod->dw("dspark.mask_embed"), mtl::Arg::B(bd_cur), mtl::Arg::V(anchor_tok)};
            } else {
                d.p = &p_dsp_init_q8;
                d.args = {mod->tw("model.llm.embed.weight"), mod->tw("model.llm.embed_norm.weight"),
                          mod->dw("dspark.mask_embed"), mtl::Arg::B(bd_cur), mtl::Arg::V(anchor_tok),
                          mtl::Arg::V(c.vocab_padded)};
            }
            ds.push_back(std::move(d));
        }

        // 2. 3 non-causal block-attention layers (in-place residual add eliminates 6 redundant copies & 6 barriers!)
        for (int il = 0; il < 3; ++il) {
            std::string lp = "dspark.layers." + std::to_string(il);
            {
                mtl::Dispatch d;
                d.p = &p_rms_norm; d.grid[0] = 8; d.tg[0] = 256;
                d.args = {mtl::Arg::B(bd_cur), mod->dw(lp + ".input_layernorm.weight"), mtl::Arg::B(bd_h), mtl::Arg::V(D)};
                ds.push_back(std::move(d));
            }
            if (use_mpp && use_dspark_f16) {
                push_f32_to_f16(ds, mtl::Arg::B(bd_h), mtl::Arg::B(b_mpp_x_f16), 8 * D, true);
                push_mpp_gemm(ds, mtl::Arg::B(w_dsp_q_f16[il]), mtl::Arg::B(b_mpp_x_f16), mtl::Arg::B(bd_q), 8, 3072, D, 3072, true);
                push_mpp_gemm(ds, mtl::Arg::B(w_dsp_k_f16[il]), mtl::Arg::B(b_mpp_x_f16), mtl::Arg::B(bd_k), 8, 1024, D, 1024, false);
                push_mpp_gemm(ds, mtl::Arg::B(w_dsp_v_f16[il]), mtl::Arg::B(b_mpp_x_f16), mtl::Arg::B(bd_v), 8, 1024, D, 1024, false);
            } else {
                push_dspark_linear(ds, lp + ".self_attn.q_proj.weight", mtl::Arg::B(bd_h), mtl::Arg::B(bd_q), 8, true);
                push_dspark_linear(ds, lp + ".self_attn.k_proj.weight", mtl::Arg::B(bd_h), mtl::Arg::B(bd_k), 8, false);
                push_dspark_linear(ds, lp + ".self_attn.v_proj.weight", mtl::Arg::B(bd_h), mtl::Arg::B(bd_v), 8, false);
            }
            {
                int nh = 24, nkv = 8;
                mtl::Dispatch dq; dq.p = &p_dsp_qk_rope; dq.grid[0] = 8; dq.grid[1] = 24; dq.tg[0] = 128;
                dq.args = {mtl::Arg::B(bd_q), mod->dw(lp + ".self_attn.q_norm.weight"),
                           mtl::Arg::V(nh), mtl::Arg::V(anchor_pos + dsp_rope_bias()), mtl::Arg::V(c.dspark_rope_theta)};
                ds.push_back(std::move(dq));
                mtl::Dispatch dk; dk.barrier = false; dk.p = &p_dsp_qk_rope; dk.grid[0] = 8; dk.grid[1] = 8; dk.tg[0] = 128;
                dk.args = {mtl::Arg::B(bd_k), mod->dw(lp + ".self_attn.k_norm.weight"),
                           mtl::Arg::V(nkv), mtl::Arg::V(anchor_pos + dsp_rope_bias()), mtl::Arg::V(c.dspark_rope_theta)};
                ds.push_back(std::move(dk));
            }
            {
                int is_swa = c.dspark_is_swa[il];
                mtl::Dispatch da; da.p = &p_dsp_attn; da.grid[0] = 8; da.grid[1] = 24; da.tg[0] = 128;
                da.args = {mtl::Arg::B(bd_q), mtl::Arg::B(bd_k), mtl::Arg::B(bd_v),
                           mtl::Arg::B(dsp_ctx_k[il]), mtl::Arg::B(dsp_ctx_v[il]), mtl::Arg::B(bd_ao),
                           mtl::Arg::V(slot), mtl::Arg::V(anchor_pos), mtl::Arg::V(is_swa),
                           mtl::Arg::V(c.dspark_swa_win), mtl::Arg::V(dsp_kv_stride[il])};
                ds.push_back(std::move(da));
            }
            if (use_mpp && use_dspark_f16) {
                push_f32_to_f16(ds, mtl::Arg::B(bd_ao), mtl::Arg::B(b_mpp_x_f16), 8 * 3072, true);
                push_mpp_gemm(ds, mtl::Arg::B(w_dsp_o_f16[il]), mtl::Arg::B(b_mpp_x_f16), mtl::Arg::B(bd_proj), 8, D, 3072, D, true);
            } else {
                push_dspark_linear(ds, lp + ".self_attn.o_proj.weight", mtl::Arg::B(bd_ao), mtl::Arg::B(bd_proj), 8);
            }
            {
                int n8d = 8 * D;
                mtl::Dispatch d; d.p = &p_add; d.grid[0] = (uint32_t)((n8d + 255) / 256); d.tg[0] = 256;
                d.args = {mtl::Arg::B(bd_cur), mtl::Arg::B(bd_proj), mtl::Arg::B(bd_cur), mtl::Arg::V(n8d)};
                ds.push_back(std::move(d));
            }
            // MLP
            {
                mtl::Dispatch d; d.p = &p_rms_norm; d.grid[0] = 8; d.tg[0] = 256;
                d.args = {mtl::Arg::B(bd_cur), mod->dw(lp + ".post_attention_layernorm.weight"), mtl::Arg::B(bd_h), mtl::Arg::V(D)};
                ds.push_back(std::move(d));
            }
            if (use_mpp && use_dspark_f16) {
                push_f32_to_f16(ds, mtl::Arg::B(bd_h), mtl::Arg::B(b_mpp_x_f16), 8 * D, true);
                push_mpp_gemm(ds, mtl::Arg::B(w_dsp_g_f16[il]), mtl::Arg::B(b_mpp_x_f16), mtl::Arg::B(bd_mg), 8, 9216, D, 9216, true);
                push_mpp_gemm(ds, mtl::Arg::B(w_dsp_u_f16[il]), mtl::Arg::B(b_mpp_x_f16), mtl::Arg::B(bd_mu), 8, 9216, D, 9216, false);
            } else {
                push_dspark_linear(ds, lp + ".mlp.gate_proj.weight", mtl::Arg::B(bd_h), mtl::Arg::B(bd_mg), 8, true);
                push_dspark_linear(ds, lp + ".mlp.up_proj.weight", mtl::Arg::B(bd_h), mtl::Arg::B(bd_mu), 8, false);
            }
            {
                int n8i = 8 * 9216;
                mtl::Dispatch d; d.p = &p_dsp_swiglu; d.grid[0] = (uint32_t)((n8i + 255) / 256); d.tg[0] = 256;
                d.args = {mtl::Arg::B(bd_mg), mtl::Arg::B(bd_mu), mtl::Arg::B(bd_mh), mtl::Arg::V(n8i)};
                ds.push_back(std::move(d));
            }
            if (use_mpp && use_dspark_f16) {
                push_f32_to_f16(ds, mtl::Arg::B(bd_mh), mtl::Arg::B(b_mpp_x_f16), 8 * 9216, true);
                push_mpp_gemm(ds, mtl::Arg::B(w_dsp_d_f16[il]), mtl::Arg::B(b_mpp_x_f16), mtl::Arg::B(bd_proj), 8, D, 9216, D, true);
            } else {
                push_dspark_linear(ds, lp + ".mlp.down_proj.weight", mtl::Arg::B(bd_mh), mtl::Arg::B(bd_proj), 8);
            }
            {
                int n8d = 8 * D;
                mtl::Dispatch d; d.p = &p_add; d.grid[0] = (uint32_t)((n8d + 255) / 256); d.tg[0] = 256;
                d.args = {mtl::Arg::B(bd_cur), mtl::Arg::B(bd_proj), mtl::Arg::B(bd_cur), mtl::Arg::V(n8d)};
                ds.push_back(std::move(d));
            }
        }

        // 3. Final norm (linearity fusion: unembed(cur[s] + corr) == base_logits[s] + bias_logits -> 7 unembeds vs 14!)
        {
            mtl::Dispatch d; d.p = &p_rms_norm; d.grid[0] = 8; d.tg[0] = 256;
            d.args = {mtl::Arg::B(bd_cur), mod->dw("dspark.norm.weight"), mtl::Arg::B(bd_cur), mtl::Arg::V(D)};
            ds.push_back(std::move(d));
        }

        // 4. EXACT Full-Vocab Low-Rank Markov Chain (M_eff = unembed @ hidden_out.weight, 51 MiB Q8_ROW!)
        //    - ONE batched mm8 unembed for all 7 base rows (~1.5 ms)
        //    - 7 exact full-vocab (200,058 tokens!) Markov steps via M_eff (~0.10 ms/step -> 0.7 ms total, 0% alpha loss!)
        const auto& mw1_ti = mod->man.get_d("dspark.markov_head.markov_w1.weight");
        if (use_dspark_meff) {
            {
                mtl::Dispatch db;
                db.p = &p_dsp_add_bias7; db.grid[0] = (uint32_t)n_steps; db.tg[0] = 256;
                db.args = {mtl::Arg::B(bd_cur), mod->dw("dspark.markov_head.hidden_out.bias"), mtl::Arg::B(bd_h)};
                ds.push_back(std::move(db));
            }
            push_trunk_linear(ds, "model.llm.unembed.weight", mtl::Arg::B(bd_h), mtl::Arg::B(b_logits), n_steps, vn);
        }
        const int V = vn;
        const int nparts_meff = (V + 31) / 32;
        for (int s = 1; s <= n_steps; ++s) {
            {
                mtl::Dispatch d;
                d.grid[0] = (5120 + 255) / 256; d.tg[0] = 256;
                if (mw1_ti.fmt == FMT_BF16) {
                    d.p = &p_dsp_mjoint_bf16;
                    d.args = {mtl::Arg::B(bd_state), mod->dw("dspark.markov_head.markov_w1.weight"),
                              mtl::Arg::B(bd_cur), mtl::Arg::B(dsp_frnn_slot, (size_t)slot * D * 4),
                              mtl::Arg::B(bd_tok_chain), mtl::Arg::B(bd_joint), mtl::Arg::V(s)};
                } else {
                    d.p = &p_dsp_mjoint_q8;
                    d.args = {mtl::Arg::B(bd_state), mod->dw("dspark.markov_head.markov_w1.weight"),
                              mtl::Arg::B(bd_cur), mtl::Arg::B(dsp_frnn_slot, (size_t)slot * D * 4),
                              mtl::Arg::B(bd_tok_chain), mtl::Arg::B(bd_joint), mtl::Arg::V(s),
                              mtl::Arg::V(c.vocab_padded)};
                }
                ds.push_back(std::move(d));
            }
            push_dspark_linear(ds, "dspark.markov_head.rnn_proj.weight", mtl::Arg::B(bd_joint), mtl::Arg::B(bd_rproj), 1);
            {
                mtl::Dispatch d; d.p = &p_dsp_mrnn; d.grid[0] = 1; d.tg[0] = 256;
                d.args = {mtl::Arg::B(bd_rproj), mod->dw("dspark.markov_head.rnn_proj.bias"),
                          mtl::Arg::B(bd_state), mtl::Arg::B(bd_latent)};
                ds.push_back(std::move(d));
            }
            if (use_draft_latent) {
                // INK_DRAFT_LATENT_DUMP sidecar: persist this step's mrnn latent before the
                // next mrnn overwrites bd_latent. Pure copy, never read back into the
                // numeric path — chain bitwise identical with env unset (no dispatch).
                mtl::Dispatch dc;
                dc.p = &p_copy_f32;
                dc.grid[0] = 1; dc.tg[0] = 256;
                dc.args = {mtl::Arg::B(bd_latent),
                           mtl::Arg::B(bd_latent_steps, (size_t)(s - 1) * 256ul * sizeof(float)),
                           mtl::Arg::V(256)};
                ds.push_back(std::move(dc));
            }
            if (use_dspark_meff) {
                const size_t boff = (size_t)(s - 1) * (size_t)V * sizeof(float);
                mtl::Dispatch dm;
                if (sampled_chain) {
                    // Sampled chain (INK_DSPARK_SAMPLED=1 + non-greedy penalty-free note):
                    // dense z rows materialize into bd_qrows as a scan side output and the
                    // token is the Gumbel-argmax of alpha·z — exact softmax sampling, no
                    // inverse-CDF cumsum error. The reduce is the same ink_argmax_part_reduce
                    // the classic scan uses (the partials carry noise-added values; only the
                    // winning id matters downstream).
                    const uint64_t step_seed = draft_rng();
                    dm.p = &p_dsp_meff_gumbelscan_q8;
                    dm.grid[0] = (uint32_t)nparts_meff; dm.tg[0] = 256;
                    dm.args = {mtl::Arg::B(b_logits, boff), mtl::Arg::B(bd_meff_sc), mtl::Arg::B(bd_meff_q),
                               mtl::Arg::B(bd_latent),
                               mtl::Arg::B(bd_qrows, (size_t)(s - 1) * (size_t)V * sizeof(float)),
                               mtl::Arg::B(bd_part_val), mtl::Arg::B(bd_part_idx),
                               mtl::Arg::V(V), mtl::Arg::V(sampled_alpha),
                               mtl::Arg::V((long long)step_seed),
                               mtl::Arg::B(bd_qn_part)};
                    ds.push_back(std::move(dm));
                    mtl::Dispatch dr;
                    dr.p = &p_argmax_part; dr.grid[0] = 1; dr.tg[0] = 256;
                    dr.args = {mtl::Arg::B(bd_part_val), mtl::Arg::B(bd_part_idx),
                               mtl::Arg::B(bd_tok_chain, (size_t)s * 4), mtl::Arg::V(nparts_meff)};
                    ds.push_back(std::move(dr));
                    // q materialization in-graph: merge the scan's softmax partials, then
                    // rewrite the dense z row in place to normalized q. bd_qrows therefore
                    // holds exact fp32 q rows when the graph completes — the host readback
                    // is a plain copy, no host math in the sampling rule.
                    mtl::Dispatch qs;
                    qs.p = &p_dsp_qsum_red; qs.grid[0] = 1; qs.tg[0] = 256;
                    qs.args = {mtl::Arg::B(bd_qn_part),
                               mtl::Arg::B(bd_qn_stat, (size_t)(s - 1) * 2 * sizeof(float)),
                               mtl::Arg::V(nparts_meff)};
                    ds.push_back(std::move(qs));
                    mtl::Dispatch qa;
                    qa.p = &p_dsp_qnorm_apply; qa.grid[0] = (uint32_t)((V + 255) / 256); qa.tg[0] = 256;
                    qa.args = {mtl::Arg::B(bd_qrows, (size_t)(s - 1) * (size_t)V * sizeof(float)),
                               mtl::Arg::B(bd_qn_stat, (size_t)(s - 1) * 2 * sizeof(float)),
                               mtl::Arg::V(V), mtl::Arg::V(sampled_alpha)};
                    ds.push_back(std::move(qa));
                } else if (use_draft_top8 && use_dspark_meff) {
                    // INK_DRAFT_TOP8_DUMP collection scan: dspark_meff_top8scan_q8 writes the
                    // SAME stride-2 top-2 partials as dspark_meff_argmax2_q8 (bit-identical
                    // scan order and tie-break), plus stride-8 top-8 partials and capped-
                    // softmax accumulators as side outputs in the scratch region behind the
                    // final slices. margin2_reduce consumes the top-2 partials exactly as in
                    // the dcut path — chain drafting is bitwise identical to the D-cut
                    // configuration, and the chain id itself is identical to the classic scan.
                    // The top-8 ids leave the reduce kernel in crop space; the vsl remap
                    // converts them to original vocab ids alongside the chain token.
                    const size_t p8off = (size_t)8 * 8;      // scan-partial scratch base (entries)
                    const size_t p2off = (size_t)8 * 2;
                    dm.p = &p_dsp_meff_top8scan_q8;
                    dm.grid[0] = (uint32_t)nparts_meff; dm.tg[0] = 256;
                    dm.args = {mtl::Arg::B(b_logits, boff), mtl::Arg::B(bd_meff_sc), mtl::Arg::B(bd_meff_q),
                               mtl::Arg::B(bd_latent), mtl::Arg::B(bd_part_val), mtl::Arg::B(bd_part_idx),
                               mtl::Arg::B(bd_top8_v, p8off * 4), mtl::Arg::B(bd_top8_i, p8off * 4),
                               mtl::Arg::B(bd_t8sum, p2off * 4), mtl::Arg::V(V), mtl::Arg::V(c.logit_softcap)};
                    ds.push_back(std::move(dm));
                    mtl::Dispatch dr;
                    dr.p = &p_dsp_margin2_red; dr.grid[0] = 1; dr.tg[0] = 256;
                    dr.args = {mtl::Arg::B(bd_part_val), mtl::Arg::B(bd_part_idx),
                               mtl::Arg::B(bd_tok_chain, (size_t)s * 4),
                               mtl::Arg::B(bd_dcut_margin, (size_t)s * 4), mtl::Arg::V(nparts_meff)};
                    ds.push_back(std::move(dr));
                    mtl::Dispatch dr8;
                    dr8.p = &p_dsp_top8_reduce; dr8.grid[0] = 1; dr8.tg[0] = 256;
                    dr8.args = {mtl::Arg::B(bd_top8_v, p8off * 4), mtl::Arg::B(bd_top8_i, p8off * 4),
                                mtl::Arg::B(bd_t8sum, p2off * 4),
                                mtl::Arg::B(bd_top8_v, (size_t)(s - 1) * 8 * 4),
                                mtl::Arg::B(bd_top8_i, (size_t)(s - 1) * 8 * 4),
                                mtl::Arg::B(bd_t8sum, (size_t)(s - 1) * 2 * 4),
                                mtl::Arg::V(nparts_meff), mtl::Arg::V(c.logit_softcap)};
                    ds.push_back(std::move(dr8));
                    push_vsl_remap(ds, mtl::Arg::B(bd_top8_i, (size_t)(s - 1) * 8 * 4), 8);
                } else if (use_dcut_margins) {
                    // D-cut scheme A: Top-2 partials (stride 2) + margin reduce; the chain id
                    // comes from the same scan with the same tie-break, so drafting is exact.
                    // The VSL remap below is orthogonal: it rewrites only the crop-row id, the
                    // margin (a difference of crop-space values) is unaffected.
                    dm.p = &p_dsp_meff_argmax2_q8;
                    dm.grid[0] = (uint32_t)nparts_meff; dm.tg[0] = 256;
                    dm.args = {mtl::Arg::B(b_logits, boff), mtl::Arg::B(bd_meff_sc), mtl::Arg::B(bd_meff_q),
                               mtl::Arg::B(bd_latent), mtl::Arg::B(bd_part_val), mtl::Arg::B(bd_part_idx), mtl::Arg::V(V)};
                    ds.push_back(std::move(dm));
                    mtl::Dispatch dr;
                    dr.p = &p_dsp_margin2_red; dr.grid[0] = 1; dr.tg[0] = 256;
                    dr.args = {mtl::Arg::B(bd_part_val), mtl::Arg::B(bd_part_idx),
                               mtl::Arg::B(bd_tok_chain, (size_t)s * 4),
                               mtl::Arg::B(bd_dcut_margin, (size_t)s * 4), mtl::Arg::V(nparts_meff)};
                    ds.push_back(std::move(dr));
                } else {
                    dm.p = &p_dsp_meff_argmax_q8;
                    dm.grid[0] = (uint32_t)nparts_meff; dm.tg[0] = 256;
                    dm.args = {mtl::Arg::B(b_logits, boff), mtl::Arg::B(bd_meff_sc), mtl::Arg::B(bd_meff_q),
                               mtl::Arg::B(bd_latent), mtl::Arg::B(bd_part_val), mtl::Arg::B(bd_part_idx), mtl::Arg::V(V)};
                    ds.push_back(std::move(dm));
                    mtl::Dispatch dr;
                    dr.p = &p_argmax_part; dr.grid[0] = 1; dr.tg[0] = 256;
                    dr.args = {mtl::Arg::B(bd_part_val), mtl::Arg::B(bd_part_idx),
                               mtl::Arg::B(bd_tok_chain, (size_t)s * 4), mtl::Arg::V(nparts_meff)};
                    ds.push_back(std::move(dr));
                }
                // crop-row -> original id before the next chain step reads it (embed/markov rows)
                push_vsl_remap(ds, mtl::Arg::B(bd_tok_chain, (size_t)s * 4), 1);
            } else {
                push_dspark_linear(ds, "dspark.markov_head.hidden_out.weight", mtl::Arg::B(bd_latent), mtl::Arg::B(bd_corr), 1);
                {
                    mtl::Dispatch d; d.p = &p_dsp_add_bias; d.grid[0] = (D + 255) / 256; d.tg[0] = 256;
                    d.args = {mtl::Arg::B(bd_corr), mod->dw("dspark.markov_head.hidden_out.bias"), mtl::Arg::V(D)};
                    ds.push_back(std::move(d));
                }
                {
                    mtl::Dispatch d; d.p = &p_add; d.grid[0] = (D + 255) / 256; d.tg[0] = 256;
                    d.args = {mtl::Arg::B(bd_cur, (size_t)s * D * 4), mtl::Arg::B(bd_corr), mtl::Arg::B(bd_comb), mtl::Arg::V(D)};
                    ds.push_back(std::move(d));
                }
                push_trunk_linear(ds, "model.llm.unembed.weight", mtl::Arg::B(bd_comb), mtl::Arg::B(bd_logits),
                                  1, vn);
                mtl::Dispatch da; da.p = &p_argmax_rows; da.grid[0] = 1; da.tg[0] = 256;
                da.args = {mtl::Arg::B(bd_logits), mtl::Arg::B(bd_tok_chain, (size_t)s * 4), mtl::Arg::V(vn)};
                ds.push_back(std::move(da));
                push_vsl_remap(ds, mtl::Arg::B(bd_tok_chain, (size_t)s * 4), 1);
            }
        }

        last_draft_gpu_ms = tl_run_graph(ds) * 1e3;
        if (use_dcut_margins && !sampled_chain) {
            std::memcpy(last_draft_margins, bd_dcut_margin.ptr, 8 * sizeof(float));
        } else {
            std::memset(last_draft_margins, 0, sizeof(last_draft_margins));
        }
        // Sampled chain: bd_qrows already holds normalized q rows (scan -> qsum_reduce ->
        // qnorm_apply all in-graph), so the host side is a plain UMA copy. The rows are the
        // exact distribution the Gumbel scan implements up to fp32 noise/Z rounding — the
        // verify's accept scalar and residual read these rows, never a reconstruction.
        if (sampled_chain) {
            const int V = vn;
            sampled_qrows.resize((size_t)n_steps * (size_t)V);
            std::memcpy(sampled_qrows.data(), bd_qrows.ptr, (size_t)n_steps * (size_t)V * sizeof(float));
            sampled_qrows_n = n_steps;
        } else {
            sampled_qrows_n = 0;
        }
        const int32_t* chain = bd_tok_chain.as<int32_t>();

        // INK_DRAFT_TOP8_DUMP=<file>: per draft chain step, append one JSONL row with the
        // drafter chain head's exact top-8 candidates + full-vocab softmax probabilities
        // q_i(v). Join keys mirror INK_VERROW_DUMP rows: pos = apos + i, plus plen to guard
        // cross-request slot reuse (fg-probe P1-1 false-match). step is a monotonically
        // increasing per-process draft counter (resets when anchor_pos returns to 0 for
        // prefill-less harnesses). ids are ORIGINAL vocab ids (the in-graph vsl remap ran
        // inside the chain dispatch list); probs are softmax over cap*tanh(z/cap) capped
        // logits, exact full-vocab normalization (Z accumulated on GPU in fp32).
        if (use_draft_top8 && use_dspark_meff && !sampled_chain) {
            const bool vsl_on = vsl.active;
            static FILE* t8fp = [] {
                const char* p = std::getenv("INK_DRAFT_TOP8_DUMP");
                if (!p || !p[0]) return (FILE*)nullptr;
                FILE* f = std::fopen(p, "a");
                if (!f) {
                    std::fprintf(stderr, "[ink TOP8] open failed: %s\n", p);
                } else {
                    std::fprintf(stderr, "[ink TOP8] draft chain-head top-8 capture -> %s "
                                         "(join key slot/pos/i/plen; ids original-vocab; probs capped-softmax)\n", p);
                }
                return f;
            }();
            static bool t8_meta_done = false;
            if (t8fp && !t8_meta_done) {
                t8_meta_done = true;
                std::string mp = std::string(std::getenv("INK_DRAFT_TOP8_DUMP")) + ".meta.json";
                FILE* mf = std::fopen(mp.c_str(), "w");
                if (mf) {
                    std::fprintf(mf, "{\"format\":1,\"join_keys\":[\"slot\",\"pos\",\"i\",\"plen\"],\"pos\":\"apos+i\",\"i\":\"draft index 0..nd-1 (verify row i)\",\"ids\":\"original vocab ids (post-vsl-remap)\",\"probs\":\"softmax over cap*tanh(z/cap) capped logits, full-vocab exact Z\",\"raw\":\"top8 values are RAW uncapped logits\",\"vsl\":%d}\n",
                                 vsl_on ? 1 : 0);
                    std::fclose(mf);
                }
            }
            static long t8_step = 0;
            if (t8fp) {
                if (anchor_pos == 0) t8_step = 0;
                const float* t8v = bd_top8_v.as<float>();
                const int32_t* t8i = bd_top8_i.as<int32_t>();
                const float* t8s = bd_t8sum.as<float>();
                const float cap = c.logit_softcap;
                const int plen = (slot >= 0 && slot < 64) ? draft_slot_plen[slot] : -1;
                const long step0 = t8_step;
                for (int i = 0; i < n_steps; ++i) {
                    const float* vv = t8v + (size_t)i * 8;
                    const int32_t* ii = t8i + (size_t)i * 8;
                    const float Z = t8s[(size_t)i * 2 + 0];
                    const float gmx = t8s[(size_t)i * 2 + 1];
                    std::fprintf(t8fp, "{\"step\":%ld,\"slot\":%d,\"apos\":%d,\"pos\":%d,\"i\":%d,\"plen\":%d,\"draft_tok\":%d,\"top8_ids\":[",
                                 step0 + i, slot, anchor_pos, anchor_pos + i, i, plen, (int)chain[i + 1]);
                    for (int k = 0; k < 8; ++k) std::fprintf(t8fp, "%s%d", k ? "," : "", ii[k]);
                    std::fprintf(t8fp, "],\"top8_probs\":[");
                    for (int k = 0; k < 8; ++k) {
                        const float z = cap * std::tanh(vv[k] / cap);
                        const float p = (Z > 0.0f) ? std::exp(z - gmx) / Z : 0.0f;
                        std::fprintf(t8fp, "%s%.8g", k ? "," : "", (double)p);
                    }
                    std::fprintf(t8fp, "],\"top8_raw\":[");
                    for (int k = 0; k < 8; ++k) std::fprintf(t8fp, "%s%.6g", k ? "," : "", (double)vv[k]);
                    std::fprintf(t8fp, "],\"fired\":1}\n");
                }
                std::fflush(t8fp);
                t8_step += n_steps;
            }
        } else if (use_draft_top8 && !use_dspark_meff) {
            static bool t8_warned = false;
            if (!t8_warned) {
                t8_warned = true;
                std::fprintf(stderr, "[ink TOP8] INK_DRAFT_TOP8_DUMP requires the M_eff chain path "
                                     "(use_dspark_meff); the classic hidden_out path is not instrumented, dump skipped\n");
            }
        }

        // INK_DRAFT_LATENT_DUMP=<file>: per chain step append one binary record =
        // 8x int32 key header + 256 fp32 latent. hdr layout:
        //   [0] magic 'DLD1' (0x444C4431)  [1] version 1  [2] slot  [3] apos
        //   [4] i (draft index 0..nd-1, dump row = chain step s = i+1, pos = apos + i)
        //   [5] plen  [6] draft_tok chain[i+1]  [7] path tag (0 = chain)
        // Keys mirror INK_DRAFT_TOP8_DUMP rows exactly, so the three streams
        // (latent x TKD2 labels x top8 candidates) join on (slot, apos, i, plen).
        // Binary not JSONL: 1 KiB/step of fp32 is too dense for text.
        if (use_draft_latent) {
            latent_dump_records(slot, anchor_pos, n_steps, bd_latent_steps.as<float>(), chain, 0);
        }

        // INK_DRAFTDUMP: dump block inputs/outputs for offline distillation alignment.
        if (const char* dp = std::getenv("INK_DRAFTDUMP")) {
            static FILE* dfp = nullptr;
            if (!dfp) dfp = std::fopen(dp, "wb");
            if (dfp) {
                std::fwrite(&anchor_tok, sizeof(int32_t), 1, dfp);
                std::fwrite(&anchor_pos, sizeof(int32_t), 1, dfp);
                std::fwrite(bd_tok_chain.ptr, sizeof(int32_t), 8, dfp);
                std::fwrite(bd_cur.ptr, sizeof(float), 8 * D, dfp);
                std::fwrite(dsp_frnn_slot.as<float>() + (size_t)slot * D, sizeof(float), D, dfp);
                std::fflush(dfp);
            }
        }

        for (int i = 0; i < n_steps; ++i) out_draft[i] = chain[i + 1];
        return n_steps;
    }

    // O(1) Concurrent GPU Commit of winning tree path[0..L-1] into KV, ShortConv, DSpark ctx KV, and f_rnn!
    void commit_tree_path(int slot, int anchor_pos, const std::vector<int32_t>& path_nodes) {
        const int L = (int)path_nodes.size();
        if (L <= 0 || L > 32) return;
        ink2::tl::TlFrame tlf;
        if (ink2::tl::on()) ink2::tl::open(tlf, "commit_tree", L, 1);
        ink2::tl::TlGuard tlg(tlf);
        const auto& c = mod->man.c;
        const int D = c.hidden;
        std::memcpy(b_tree_path.ptr, path_nodes.data(), (size_t)L * sizeof(int32_t));

        std::vector<mtl::Dispatch> ds;
        ds.reserve(c.n_visits * 5 + 4);
        int C_kv = c.n_kv * c.head_dim;
        int C_d = D;
        for (int v = 0; v < c.n_visits; ++v) {
            const int ip = c.phys_for_visit(v);
            int swa_i = c.is_swa[ip] ? 1 : 0;
            {
                mtl::Dispatch d;
                d.barrier = false;
                d.p = &p_kv_tree_commit_f16;
                d.grid[0] = (uint32_t)L; d.grid[1] = (uint32_t)c.n_kv; d.tg[0] = 128;
                d.args = {mtl::Arg::B(tree_k[v]), mtl::Arg::B(tree_v[v]),
                          mtl::Arg::B(kv_k[v]), mtl::Arg::B(kv_v[v]),
                          mtl::Arg::B(b_tree_path), mtl::Arg::V(slot), mtl::Arg::V(anchor_pos),
                          mtl::Arg::V(swa_i), mtl::Arg::V(visit_kv_stride[v]), mtl::Arg::V(kv_fp8)};
                ds.push_back(std::move(d));
            }
            auto push_sc_commit = [&](const mtl::Buffer& raw_b, const mtl::Buffer& hist_b, int C_ch) {
                mtl::Dispatch d;
                d.barrier = false;
                d.p = &p_sconv4_tree_commit;
                d.grid[0] = (uint32_t)((C_ch + 255) / 256); d.tg[0] = 256;
                d.args = {mtl::Arg::B(raw_b), mtl::Arg::B(hist_b), mtl::Arg::B(b_tree_path),
                          mtl::Arg::V(slot), mtl::Arg::V(L), mtl::Arg::V(C_ch)};
                ds.push_back(std::move(d));
            };
            push_sc_commit(sc_ring_k[v],    sc_hist_k[v],    C_kv);
            push_sc_commit(sc_ring_v[v],    sc_hist_v[v],    C_kv);
            push_sc_commit(sc_ring_attn[v], sc_hist_attn[v], C_d);
            push_sc_commit(sc_ring_mlp[v],  sc_hist_mlp[v],  C_d);
        }
        if (use_dspark) {
            for (int dl = 0; dl < 3; ++dl) {
                mtl::Dispatch d;
                d.barrier = false;
                d.p = &p_dsp_ctx_kv_tree_commit;
                d.grid[0] = (uint32_t)L; d.grid[1] = 8; d.tg[0] = 128;
                d.args = {mtl::Arg::B(dsp_tree_k[dl]), mtl::Arg::B(dsp_tree_v[dl]),
                          mtl::Arg::B(dsp_ctx_k[dl]), mtl::Arg::B(dsp_ctx_v[dl]),
                          mtl::Arg::B(b_tree_path), mtl::Arg::V(slot), mtl::Arg::V(anchor_pos),
                          mtl::Arg::V(dsp_kv_stride[dl])};
                ds.push_back(std::move(d));
            }
        }
        tl_run_graph(ds);
        if (use_dspark) {
            const int last_node = path_nodes.back();
            std::memcpy(dsp_frnn_slot.as<float>() + (size_t)slot * D,
                        dsp_frnn_tmp.as<float>() + (size_t)last_node * D,
                        (size_t)D * sizeof(float));
        }
    }

    // Multi-Branch Tree DSpark Drafter (Exact 0.00000 KLD, zero extra 3-layer DSpark or unembed compute!)
    // Builds a probability-optimal draft tree of up to `tree_budget` nodes (e.g. 12, 16, 24; <= 32) rooted at anchor_tok.
    int dspark_draft_tree(int slot, int32_t anchor_tok, int anchor_pos, int tree_budget, InkDraftTree& out) {
        out.M = 0;
        out.tok_ids.clear(); out.parents.clear(); out.depths.clear(); out.anc_masks.clear();
        tree_budget = std::max(2, std::min(32, tree_budget));
        if (!use_dspark || !use_dspark_meff || anchor_pos <= 0) return 0;
        ink2::tl::TlFrame tlf;
        if (ink2::tl::on()) ink2::tl::open(tlf, "draft_tree", tree_budget, 1);
        ink2::tl::TlGuard tlg(tlf);
        const auto& c = mod->man.c;
        const int main_len = std::min(7, std::min(tree_budget - 1, max_ctx - anchor_pos - 2));
        if (main_len <= 0) return 0;
        const int D = c.hidden;
        const int V = vn;
        const int nparts_meff = (V + 31) / 32;

        // Seed tok_chain[0] = anchor_tok and zero initial Markov state bd_tree_states[0]
        bd_tok_chain.as<int32_t>()[0] = anchor_tok;
        std::memset(bd_tree_states.ptr, 0, 256 * sizeof(float));

        std::vector<mtl::Dispatch> ds;
        ds.reserve(256);
        auto push_copy = [&](const mtl::Arg& src, const mtl::Arg& dst, int n_floats) {
            mtl::Dispatch d;
            d.p = &p_copy_f32;
            d.grid[0] = (uint32_t)((n_floats + 255) / 256); d.tg[0] = 256;
            d.args = {src, dst, mtl::Arg::V(n_floats)};
            ds.push_back(std::move(d));
        };

        // Phase A: 1) Init Block-8 + 3 non-causal DSpark layers + Final norm + batched unembed(main_len)
        {
            const auto& eti = mod->man.get("model.llm.embed.weight");
            mtl::Dispatch d;
            d.grid[0] = 8; d.tg[0] = 256;
            if (eti.fmt == FMT_BF16) {
                d.p = &p_dsp_init_bf16;
                d.args = {mod->tw("model.llm.embed.weight"), mod->tw("model.llm.embed_norm.weight"),
                          mod->dw("dspark.mask_embed"), mtl::Arg::B(bd_cur), mtl::Arg::V(anchor_tok)};
            } else {
                d.p = &p_dsp_init_q8;
                d.args = {mod->tw("model.llm.embed.weight"), mod->tw("model.llm.embed_norm.weight"),
                          mod->dw("dspark.mask_embed"), mtl::Arg::B(bd_cur), mtl::Arg::V(anchor_tok),
                          mtl::Arg::V(c.vocab_padded)};
            }
            ds.push_back(std::move(d));
        }
        for (int il = 0; il < 3; ++il) {
            std::string lp = "dspark.layers." + std::to_string(il);
            {
                mtl::Dispatch d;
                d.p = &p_rms_norm; d.grid[0] = 8; d.tg[0] = 256;
                d.args = {mtl::Arg::B(bd_cur), mod->dw(lp + ".input_layernorm.weight"), mtl::Arg::B(bd_h), mtl::Arg::V(D)};
                ds.push_back(std::move(d));
            }
            if (use_mpp && use_dspark_f16) {
                push_f32_to_f16(ds, mtl::Arg::B(bd_h), mtl::Arg::B(b_mpp_x_f16), 8 * D, true);
                push_mpp_gemm(ds, mtl::Arg::B(w_dsp_q_f16[il]), mtl::Arg::B(b_mpp_x_f16), mtl::Arg::B(bd_q), 8, 3072, D, 3072, true);
                push_mpp_gemm(ds, mtl::Arg::B(w_dsp_k_f16[il]), mtl::Arg::B(b_mpp_x_f16), mtl::Arg::B(bd_k), 8, 1024, D, 1024, false);
                push_mpp_gemm(ds, mtl::Arg::B(w_dsp_v_f16[il]), mtl::Arg::B(b_mpp_x_f16), mtl::Arg::B(bd_v), 8, 1024, D, 1024, false);
            } else {
                push_dspark_linear(ds, lp + ".self_attn.q_proj.weight", mtl::Arg::B(bd_h), mtl::Arg::B(bd_q), 8, true);
                push_dspark_linear(ds, lp + ".self_attn.k_proj.weight", mtl::Arg::B(bd_h), mtl::Arg::B(bd_k), 8, false);
                push_dspark_linear(ds, lp + ".self_attn.v_proj.weight", mtl::Arg::B(bd_h), mtl::Arg::B(bd_v), 8, false);
            }
            {
                int nh = 24, nkv = 8;
                mtl::Dispatch dq; dq.p = &p_dsp_qk_rope; dq.grid[0] = 8; dq.grid[1] = 24; dq.tg[0] = 128;
                dq.args = {mtl::Arg::B(bd_q), mod->dw(lp + ".self_attn.q_norm.weight"),
                           mtl::Arg::V(nh), mtl::Arg::V(anchor_pos + dsp_rope_bias()), mtl::Arg::V(c.dspark_rope_theta)};
                ds.push_back(std::move(dq));
                mtl::Dispatch dk; dk.barrier = false; dk.p = &p_dsp_qk_rope; dk.grid[0] = 8; dk.grid[1] = 8; dk.tg[0] = 128;
                dk.args = {mtl::Arg::B(bd_k), mod->dw(lp + ".self_attn.k_norm.weight"),
                           mtl::Arg::V(nkv), mtl::Arg::V(anchor_pos + dsp_rope_bias()), mtl::Arg::V(c.dspark_rope_theta)};
                ds.push_back(std::move(dk));
            }
            {
                int is_swa = c.dspark_is_swa[il];
                mtl::Dispatch da; da.p = &p_dsp_attn; da.grid[0] = 8; da.grid[1] = 24; da.tg[0] = 128;
                da.args = {mtl::Arg::B(bd_q), mtl::Arg::B(bd_k), mtl::Arg::B(bd_v),
                           mtl::Arg::B(dsp_ctx_k[il]), mtl::Arg::B(dsp_ctx_v[il]), mtl::Arg::B(bd_ao),
                           mtl::Arg::V(slot), mtl::Arg::V(anchor_pos), mtl::Arg::V(is_swa),
                           mtl::Arg::V(c.dspark_swa_win), mtl::Arg::V(dsp_kv_stride[il])};
                ds.push_back(std::move(da));
            }
            if (use_mpp && use_dspark_f16) {
                push_f32_to_f16(ds, mtl::Arg::B(bd_ao), mtl::Arg::B(b_mpp_x_f16), 8 * 3072, true);
                push_mpp_gemm(ds, mtl::Arg::B(w_dsp_o_f16[il]), mtl::Arg::B(b_mpp_x_f16), mtl::Arg::B(bd_proj), 8, D, 3072, D, true);
            } else {
                push_dspark_linear(ds, lp + ".self_attn.o_proj.weight", mtl::Arg::B(bd_ao), mtl::Arg::B(bd_proj), 8);
            }
            {
                int n8d = 8 * D;
                mtl::Dispatch d; d.p = &p_add; d.grid[0] = (uint32_t)((n8d + 255) / 256); d.tg[0] = 256;
                d.args = {mtl::Arg::B(bd_cur), mtl::Arg::B(bd_proj), mtl::Arg::B(bd_cur), mtl::Arg::V(n8d)};
                ds.push_back(std::move(d));
            }
            {
                mtl::Dispatch d; d.p = &p_rms_norm; d.grid[0] = 8; d.tg[0] = 256;
                d.args = {mtl::Arg::B(bd_cur), mod->dw(lp + ".post_attention_layernorm.weight"), mtl::Arg::B(bd_h), mtl::Arg::V(D)};
                ds.push_back(std::move(d));
            }
            if (use_mpp && use_dspark_f16) {
                push_f32_to_f16(ds, mtl::Arg::B(bd_h), mtl::Arg::B(b_mpp_x_f16), 8 * D, true);
                push_mpp_gemm(ds, mtl::Arg::B(w_dsp_g_f16[il]), mtl::Arg::B(b_mpp_x_f16), mtl::Arg::B(bd_mg), 8, 9216, D, 9216, true);
                push_mpp_gemm(ds, mtl::Arg::B(w_dsp_u_f16[il]), mtl::Arg::B(b_mpp_x_f16), mtl::Arg::B(bd_mu), 8, 9216, D, 9216, false);
            } else {
                push_dspark_linear(ds, lp + ".mlp.gate_proj.weight", mtl::Arg::B(bd_h), mtl::Arg::B(bd_mg), 8, true);
                push_dspark_linear(ds, lp + ".mlp.up_proj.weight", mtl::Arg::B(bd_h), mtl::Arg::B(bd_mu), 8, false);
            }
            {
                int n8i = 8 * 9216;
                mtl::Dispatch d; d.p = &p_dsp_swiglu; d.grid[0] = (uint32_t)((n8i + 255) / 256); d.tg[0] = 256;
                d.args = {mtl::Arg::B(bd_mg), mtl::Arg::B(bd_mu), mtl::Arg::B(bd_mh), mtl::Arg::V(n8i)};
                ds.push_back(std::move(d));
            }
            if (use_mpp && use_dspark_f16) {
                push_f32_to_f16(ds, mtl::Arg::B(bd_mh), mtl::Arg::B(b_mpp_x_f16), 8 * 9216, true);
                push_mpp_gemm(ds, mtl::Arg::B(w_dsp_d_f16[il]), mtl::Arg::B(b_mpp_x_f16), mtl::Arg::B(bd_proj), 8, D, 9216, D, true);
            } else {
                push_dspark_linear(ds, lp + ".mlp.down_proj.weight", mtl::Arg::B(bd_mh), mtl::Arg::B(bd_proj), 8);
            }
            {
                int n8d = 8 * D;
                mtl::Dispatch d; d.p = &p_add; d.grid[0] = (uint32_t)((n8d + 255) / 256); d.tg[0] = 256;
                d.args = {mtl::Arg::B(bd_cur), mtl::Arg::B(bd_proj), mtl::Arg::B(bd_cur), mtl::Arg::V(n8d)};
                ds.push_back(std::move(d));
            }
        }
        {
            mtl::Dispatch d; d.p = &p_rms_norm; d.grid[0] = 8; d.tg[0] = 256;
            d.args = {mtl::Arg::B(bd_cur), mod->dw("dspark.norm.weight"), mtl::Arg::B(bd_cur), mtl::Arg::V(D)};
            ds.push_back(std::move(d));
        }
        {
            mtl::Dispatch db;
            db.p = &p_dsp_add_bias7; db.grid[0] = (uint32_t)main_len; db.tg[0] = 256;
            db.args = {mtl::Arg::B(bd_cur), mod->dw("dspark.markov_head.hidden_out.bias"), mtl::Arg::B(bd_h)};
            ds.push_back(std::move(db));
        }
        push_trunk_linear(ds, "model.llm.unembed.weight", mtl::Arg::B(bd_h), mtl::Arg::B(b_logits), main_len, V);

        // Phase A: 2) Main chain 1..main_len, saving bd_tree_states[1..main_len] AND full-vocab Top-3!
        const auto& mw1_ti = mod->man.get_d("dspark.markov_head.markov_w1.weight");
        for (int s = 1; s <= main_len; ++s) {
            const size_t sin_off  = (size_t)(s - 1) * 256ul * sizeof(float);
            const size_t sout_off = (size_t)s * 256ul * sizeof(float);
            int tidx = s - 1;
            {
                mtl::Dispatch d;
                d.grid[0] = (5120 + 255) / 256; d.tg[0] = 256;
                if (mw1_ti.fmt == FMT_BF16) {
                    d.p = &p_dsp_mjoint_tree_bf16;
                    d.args = {mtl::Arg::B(bd_tree_states, sin_off), mod->dw("dspark.markov_head.markov_w1.weight"),
                              mtl::Arg::B(bd_cur), mtl::Arg::B(dsp_frnn_slot, (size_t)slot * D * 4),
                              mtl::Arg::B(bd_tok_chain), mtl::Arg::B(bd_joint), mtl::Arg::V(tidx), mtl::Arg::V(s)};
                } else {
                    d.p = &p_dsp_mjoint_tree_q8;
                    d.args = {mtl::Arg::B(bd_tree_states, sin_off), mod->dw("dspark.markov_head.markov_w1.weight"),
                              mtl::Arg::B(bd_cur), mtl::Arg::B(dsp_frnn_slot, (size_t)slot * D * 4),
                              mtl::Arg::B(bd_tok_chain), mtl::Arg::B(bd_joint), mtl::Arg::V(tidx), mtl::Arg::V(s),
                              mtl::Arg::V(c.vocab_padded)};
                }
                ds.push_back(std::move(d));
            }
            push_dspark_linear(ds, "dspark.markov_head.rnn_proj.weight", mtl::Arg::B(bd_joint), mtl::Arg::B(bd_rproj), 1);
            {
                mtl::Dispatch d; d.p = &p_dsp_mrnn_tree; d.grid[0] = 1; d.tg[0] = 256;
                d.args = {mtl::Arg::B(bd_rproj), mod->dw("dspark.markov_head.rnn_proj.bias"),
                          mtl::Arg::B(bd_tree_states, sin_off), mtl::Arg::B(bd_tree_states, sout_off), mtl::Arg::B(bd_latent)};
                ds.push_back(std::move(d));
            }
            {
                const size_t boff = (size_t)(s - 1) * (size_t)V * sizeof(float);
                mtl::Dispatch dm;
                dm.p = &p_dsp_meff_top3_q8; dm.grid[0] = (uint32_t)nparts_meff; dm.tg[0] = 256;
                dm.args = {mtl::Arg::B(b_logits, boff), mtl::Arg::B(bd_meff_sc), mtl::Arg::B(bd_meff_q),
                           mtl::Arg::B(bd_latent), mtl::Arg::B(bd_part_val), mtl::Arg::B(bd_part_idx), mtl::Arg::V(V)};
                ds.push_back(std::move(dm));
                mtl::Dispatch dr;
                dr.p = &p_dsp_top3_red; dr.grid[0] = 1; dr.tg[0] = 256;
                dr.args = {mtl::Arg::B(bd_part_val), mtl::Arg::B(bd_part_idx),
                           mtl::Arg::B(bd_tok_chain, (size_t)s * 4),
                           mtl::Arg::B(bd_tree_top3_i, (size_t)(s - 1) * 3ul * 4),
                           mtl::Arg::B(bd_tree_top3_v, (size_t)(s - 1) * 3ul * 4),
                           mtl::Arg::V(nparts_meff)};
                ds.push_back(std::move(dr));
                // crop-row -> original ids: the main-chain token feeds the next step's embed/markov
                // lookups, and the top-3 branch candidates seed bd_tree_btoks through the host planner
                push_vsl_remap(ds, mtl::Arg::B(bd_tok_chain, (size_t)s * 4), 1);
                push_vsl_remap(ds, mtl::Arg::B(bd_tree_top3_i, (size_t)(s - 1) * 3ul * 4), 3);
            }
        }
        tl_run_graph(ds);

        // INK_DRAFT_LATENT_DUMP tree path: main-stem latents are already persistent in
        // bd_tree_states[1..main_len] (mrnn_tree writes them in-place, zero added
        // dispatches) — the host read is free. Record i (step s = i+1) reads slot s.
        // Written before the planner mutates nothing of consequence (Phase-B uses
        // scratch slot 8, never slots 1..main_len). hdr[7] = 1 tags tree-main rows.
        if (use_draft_latent) {
            latent_dump_records(slot, anchor_pos, main_len,
                                bd_tree_states.as<float>() + 256,
                                bd_tok_chain.as<int32_t>(), 1);
        }

        // Unified Probability-Optimal Tree Planner:
        // Competes BOTH main-chain depths (s=2..main_len) AND branches (top2/top3 + continuations) in ONE
        // expected-yield priority queue! Automatically produces pure 7-deep chains on confident code (0 Phase-B!)
        // and compact branching trees on uncertain chat/math (same M=6..8 verify cost, higher alpha!).
        const int32_t* t3i = bd_tree_top3_i.as<int32_t>();
        const float*   t3v = bd_tree_top3_v.as<float>();
        out.tok_ids.push_back(anchor_tok);
        out.parents.push_back(-1);
        out.depths.push_back(0);
        out.anc_masks.push_back(1u);

        // Always include depth-1 top-1 (node 1)
        out.tok_ids.push_back(t3i[0]);
        out.parents.push_back(0);
        out.depths.push_back(1);
        out.anc_masks.push_back(3u);

        const int rem_budget = tree_budget - 2;
        if (rem_budget <= 0) { out.M = (int)out.tok_ids.size(); return out.M; }

        struct BrCand { int s; int rank; int32_t root_tok; double root_p; int count = 0; };
        std::vector<BrCand> cands;
        cands.reserve(main_len * 2);
        struct NodeChoice { double score; int is_main; int idx; int off; };
        std::vector<NodeChoice> choices;
        choices.reserve(80);

        double surv = 1.0;
        for (int s = 1; s <= main_len; ++s) {
            const float v0 = t3v[(s - 1) * 3 + 0];
            const float v1 = t3v[(s - 1) * 3 + 1];
            const float v2 = t3v[(s - 1) * 3 + 2];
            const int32_t i0 = t3i[(s - 1) * 3 + 0];
            const int32_t i1 = t3i[(s - 1) * 3 + 1];
            const int32_t i2 = t3i[(s - 1) * 3 + 2];
            const double e1 = std::exp(std::max(-20.0, (double)(v1 - v0) / 1.25));
            const double e2 = std::exp(std::max(-20.0, (double)(v2 - v0) / 1.25));
            const double z = 1.0 + e1 + e2 + 0.15;
            const double p0 = 1.0 / z, p1 = e1 / z, p2 = e2 / z;
            if (s >= 2) choices.push_back({surv * p0, 1, s, 0});
            if (i1 != i0) {
                const int ci = (int)cands.size();
                cands.push_back({s, 1, i1, surv * p1, 0});
                double w = surv * p1;
                for (int off = 0; off <= main_len - s; ++off) {
                    choices.push_back({w, 0, ci, off});
                    w *= 0.65;
                }
            }
            if (i2 != i0 && i2 != i1) {
                const int ci = (int)cands.size();
                cands.push_back({s, 2, i2, surv * p2, 0});
                double w = surv * p2;
                for (int off = 0; off <= main_len - s; ++off) {
                    choices.push_back({w, 0, ci, off});
                    w *= 0.65;
                }
            }
            surv *= p0;
        }
        std::sort(choices.begin(), choices.end(), [](const NodeChoice& a, const NodeChoice& b) {
            return a.score > b.score;
        });

        int chosen_main = 1, used_nodes = 0, active_branches = 0;
        for (const auto& ch : choices) {
            if (used_nodes >= rem_budget) break;
            if (ch.is_main) {
                if (ch.idx <= chosen_main) continue;
                chosen_main = ch.idx;
                ++used_nodes;
            } else {
                const int ci = ch.idx;
                if (cands[ci].s - 1 > chosen_main) continue;
                if (cands[ci].count == 0) {
                    if (active_branches >= 8) continue;
                    ++active_branches;
                }
                if (ch.off + 1 <= cands[ci].count) continue;
                cands[ci].count = ch.off + 1;
                ++used_nodes;
            }
        }

        // Append selected main-chain depths 2..chosen_main (nodes 2..chosen_main)
        for (int s = 2; s <= chosen_main; ++s) {
            out.tok_ids.push_back(t3i[(s - 1) * 3 + 0]);
            out.parents.push_back(s - 1);
            out.depths.push_back(s);
            out.anc_masks.push_back(out.anc_masks[s - 1] | (1u << s));
        }

        // Collect selected branches; run Phase B ONLY for continuations (count > 1)!
        std::vector<BrCand> sel;
        int32_t* btoks = bd_tree_btoks.as<int32_t>();
        bool need_phase_b = false;
        for (const auto& bc : cands) {
            if (bc.count > 0) {
                const int bi = (int)sel.size();
                btoks[bi * 8 + 0] = bc.root_tok;
                if (bc.count > 1) need_phase_b = true;
                sel.push_back(bc);
            }
        }

        if (need_phase_b) {
            std::vector<mtl::Dispatch> dsb;
            dsb.reserve(128);
            const size_t scratch_st_off = 8ul * 256ul * sizeof(float);
            for (int bi = 0; bi < (int)sel.size(); ++bi) {
                const auto& bc = sel[bi];
                const int n_cont = bc.count - 1;
                if (n_cont <= 0) continue;
                for (int k = 1; k <= n_cont; ++k) {
                    const int step_s = bc.s + k;
                    const size_t sin_off = (k == 1) ? ((size_t)bc.s * 256ul * sizeof(float)) : scratch_st_off;
                    int tidx = bi * 8 + (k - 1);
                    {
                        mtl::Dispatch d;
                        d.grid[0] = (5120 + 255) / 256; d.tg[0] = 256;
                        if (mw1_ti.fmt == FMT_BF16) {
                            d.p = &p_dsp_mjoint_tree_bf16;
                            d.args = {mtl::Arg::B(bd_tree_states, sin_off), mod->dw("dspark.markov_head.markov_w1.weight"),
                                      mtl::Arg::B(bd_cur), mtl::Arg::B(dsp_frnn_slot, (size_t)slot * D * 4),
                                      mtl::Arg::B(bd_tree_btoks), mtl::Arg::B(bd_joint), mtl::Arg::V(tidx), mtl::Arg::V(step_s)};
                        } else {
                            d.p = &p_dsp_mjoint_tree_q8;
                            d.args = {mtl::Arg::B(bd_tree_states, sin_off), mod->dw("dspark.markov_head.markov_w1.weight"),
                                      mtl::Arg::B(bd_cur), mtl::Arg::B(dsp_frnn_slot, (size_t)slot * D * 4),
                                      mtl::Arg::B(bd_tree_btoks), mtl::Arg::B(bd_joint), mtl::Arg::V(tidx), mtl::Arg::V(step_s),
                                      mtl::Arg::V(c.vocab_padded)};
                        }
                        dsb.push_back(std::move(d));
                    }
                    push_dspark_linear(dsb, "dspark.markov_head.rnn_proj.weight", mtl::Arg::B(bd_joint), mtl::Arg::B(bd_rproj), 1);
                    {
                        mtl::Dispatch d; d.p = &p_dsp_mrnn_tree; d.grid[0] = 1; d.tg[0] = 256;
                        d.args = {mtl::Arg::B(bd_rproj), mod->dw("dspark.markov_head.rnn_proj.bias"),
                                  mtl::Arg::B(bd_tree_states, sin_off), mtl::Arg::B(bd_tree_states, scratch_st_off), mtl::Arg::B(bd_latent)};
                        dsb.push_back(std::move(d));
                    }
                    {
                        const size_t boff = (size_t)(step_s - 1) * (size_t)V * sizeof(float);
                        mtl::Dispatch dm;
                        dm.p = &p_dsp_meff_argmax_q8; dm.grid[0] = (uint32_t)nparts_meff; dm.tg[0] = 256;
                        dm.args = {mtl::Arg::B(b_logits, boff), mtl::Arg::B(bd_meff_sc), mtl::Arg::B(bd_meff_q),
                                   mtl::Arg::B(bd_latent), mtl::Arg::B(bd_part_val), mtl::Arg::B(bd_part_idx), mtl::Arg::V(V)};
                        dsb.push_back(std::move(dm));
                        mtl::Dispatch dr;
                        dr.p = &p_argmax_part; dr.grid[0] = 1; dr.tg[0] = 256;
                        dr.args = {mtl::Arg::B(bd_part_val), mtl::Arg::B(bd_part_idx),
                                   mtl::Arg::B(bd_tree_btoks, (size_t)(bi * 8 + k) * sizeof(int32_t)), mtl::Arg::V(nparts_meff)};
                        dsb.push_back(std::move(dr));
                        push_vsl_remap(dsb, mtl::Arg::B(bd_tree_btoks, (size_t)(bi * 8 + k) * sizeof(int32_t)), 1);
                    }
                }
            }
            tl_run_graph(dsb);
        }

        // Assemble final topologically-sorted tree (unique children per parent guaranteed!)
        for (int bi = 0; bi < (int)sel.size(); ++bi) {
            const auto& bc = sel[bi];
            int par = bc.s - 1;
            for (int k = 0; k < bc.count; ++k) {
                if ((int)out.tok_ids.size() >= tree_budget) break;
                const int32_t tok = btoks[bi * 8 + k];
                int dup = -1;
                for (int idx = par + 1; idx < (int)out.tok_ids.size(); ++idx) {
                    if (out.parents[idx] == par && out.tok_ids[idx] == tok) { dup = idx; break; }
                }
                if (dup >= 0) {
                    par = dup;
                    continue;
                }
                const int nid = (int)out.tok_ids.size();
                out.tok_ids.push_back(tok);
                out.parents.push_back(par);
                out.depths.push_back(bc.s + k);
                out.anc_masks.push_back(out.anc_masks[par] | (1u << nid));
                par = nid;
            }
        }
        out.M = (int)out.tok_ids.size();
        out.is_linear = true;
        for (int i = 1; i < out.M; ++i) if (out.parents[i] != i - 1) { out.is_linear = false; break; }
        return out.M;
    }

    // True W=4 Parallel On-GPU Markov Beam Tree + Sparse-MoE Bayes-Optimal Dynamic Tree Sizing!
    // - Runs 3-layer DSpark + batched unembed + W=4 7-step Parallel Beam Search in ONE SINGLE Metal CB (0 host sync!)
    // - Reads 51 MiB M_eff ONCE across all 4 beams (~0.14 ms/depth) -> produces 52-node exact beam pool
    // - Selects Bayes-optimal M* maximizing (1 + sum p_k) / (T_draft + T_verify(M)) on Apple Silicon Sparse MoE!
    int dspark_draft_beam_tree(int slot, int32_t anchor_tok, int anchor_pos, int max_budget,
                               bool dynamic_bayes, InkDraftTree& out, int max_depth_cap = 7) {
        out.M = 0; out.is_linear = false; out.expected_gain = 1.0f;
        out.tok_ids.clear(); out.parents.clear(); out.depths.clear(); out.anc_masks.clear();
        max_budget = std::max(2, std::min(32, max_budget));
        if (!use_dspark || !use_dspark_meff || anchor_pos <= 0) return 0;
        const auto& c = mod->man.c;
        const int max_depth = std::min(max_depth_cap, std::min(7, std::min(max_budget - 1, max_ctx - anchor_pos - 2)));
        if (max_depth <= 0) return 0;
        ink2::tl::TlFrame tlf;
        if (ink2::tl::on()) ink2::tl::open(tlf, "draft_beam", max_budget, 1);
        ink2::tl::TlGuard tlg(tlf);
        const int D = c.hidden;
        const int V = vn;
        const int nparts = (V + 31) / 32;

        bd_tok_chain.as<int32_t>()[0] = anchor_tok;
        std::memset(bd_tree_states.ptr, 0, 256 * sizeof(float));

        std::vector<mtl::Dispatch> ds;
        ds.reserve(256);

        // 1. Init Block-8 + 3 non-causal DSpark layers + Final norm + batched unembed(max_depth)
        {
            const auto& eti = mod->man.get("model.llm.embed.weight");
            mtl::Dispatch d;
            d.grid[0] = 8; d.tg[0] = 256;
            if (eti.fmt == FMT_BF16) {
                d.p = &p_dsp_init_bf16;
                d.args = {mod->tw("model.llm.embed.weight"), mod->tw("model.llm.embed_norm.weight"),
                          mod->dw("dspark.mask_embed"), mtl::Arg::B(bd_cur), mtl::Arg::V(anchor_tok)};
            } else {
                d.p = &p_dsp_init_q8;
                d.args = {mod->tw("model.llm.embed.weight"), mod->tw("model.llm.embed_norm.weight"),
                          mod->dw("dspark.mask_embed"), mtl::Arg::B(bd_cur), mtl::Arg::V(anchor_tok),
                          mtl::Arg::V(c.vocab_padded)};
            }
            ds.push_back(std::move(d));
        }
        for (int il = 0; il < 3; ++il) {
            std::string lp = "dspark.layers." + std::to_string(il);
            {
                mtl::Dispatch d; d.p = &p_rms_norm; d.grid[0] = 8; d.tg[0] = 256;
                d.args = {mtl::Arg::B(bd_cur), mod->dw(lp + ".input_layernorm.weight"), mtl::Arg::B(bd_h), mtl::Arg::V(D)};
                ds.push_back(std::move(d));
            }
            if (use_mpp && use_dspark_f16) {
                push_f32_to_f16(ds, mtl::Arg::B(bd_h), mtl::Arg::B(b_mpp_x_f16), 8 * D, true);
                push_mpp_gemm(ds, mtl::Arg::B(w_dsp_q_f16[il]), mtl::Arg::B(b_mpp_x_f16), mtl::Arg::B(bd_q), 8, 3072, D, 3072, true);
                push_mpp_gemm(ds, mtl::Arg::B(w_dsp_k_f16[il]), mtl::Arg::B(b_mpp_x_f16), mtl::Arg::B(bd_k), 8, 1024, D, 1024, false);
                push_mpp_gemm(ds, mtl::Arg::B(w_dsp_v_f16[il]), mtl::Arg::B(b_mpp_x_f16), mtl::Arg::B(bd_v), 8, 1024, D, 1024, false);
            } else {
                push_dspark_linear(ds, lp + ".self_attn.q_proj.weight", mtl::Arg::B(bd_h), mtl::Arg::B(bd_q), 8, true);
                push_dspark_linear(ds, lp + ".self_attn.k_proj.weight", mtl::Arg::B(bd_h), mtl::Arg::B(bd_k), 8, false);
                push_dspark_linear(ds, lp + ".self_attn.v_proj.weight", mtl::Arg::B(bd_h), mtl::Arg::B(bd_v), 8, false);
            }
            {
                int nh = 24, nkv = 8;
                mtl::Dispatch dq; dq.p = &p_dsp_qk_rope; dq.grid[0] = 8; dq.grid[1] = 24; dq.tg[0] = 128;
                dq.args = {mtl::Arg::B(bd_q), mod->dw(lp + ".self_attn.q_norm.weight"),
                           mtl::Arg::V(nh), mtl::Arg::V(anchor_pos + dsp_rope_bias()), mtl::Arg::V(c.dspark_rope_theta)};
                ds.push_back(std::move(dq));
                mtl::Dispatch dk; dk.barrier = false; dk.p = &p_dsp_qk_rope; dk.grid[0] = 8; dk.grid[1] = 8; dk.tg[0] = 128;
                dk.args = {mtl::Arg::B(bd_k), mod->dw(lp + ".self_attn.k_norm.weight"),
                           mtl::Arg::V(nkv), mtl::Arg::V(anchor_pos + dsp_rope_bias()), mtl::Arg::V(c.dspark_rope_theta)};
                ds.push_back(std::move(dk));
            }
            {
                int is_swa = c.dspark_is_swa[il];
                mtl::Dispatch da; da.p = &p_dsp_attn; da.grid[0] = 8; da.grid[1] = 24; da.tg[0] = 128;
                da.args = {mtl::Arg::B(bd_q), mtl::Arg::B(bd_k), mtl::Arg::B(bd_v),
                           mtl::Arg::B(dsp_ctx_k[il]), mtl::Arg::B(dsp_ctx_v[il]), mtl::Arg::B(bd_ao),
                           mtl::Arg::V(slot), mtl::Arg::V(anchor_pos), mtl::Arg::V(is_swa),
                           mtl::Arg::V(c.dspark_swa_win), mtl::Arg::V(dsp_kv_stride[il])};
                ds.push_back(std::move(da));
            }
            if (use_mpp && use_dspark_f16) {
                push_f32_to_f16(ds, mtl::Arg::B(bd_ao), mtl::Arg::B(b_mpp_x_f16), 8 * 3072, true);
                push_mpp_gemm(ds, mtl::Arg::B(w_dsp_o_f16[il]), mtl::Arg::B(b_mpp_x_f16), mtl::Arg::B(bd_proj), 8, D, 3072, D, true);
            } else {
                push_dspark_linear(ds, lp + ".self_attn.o_proj.weight", mtl::Arg::B(bd_ao), mtl::Arg::B(bd_proj), 8);
            }
            {
                int n8d = 8 * D;
                mtl::Dispatch d; d.p = &p_add; d.grid[0] = (uint32_t)((n8d + 255) / 256); d.tg[0] = 256;
                d.args = {mtl::Arg::B(bd_cur), mtl::Arg::B(bd_proj), mtl::Arg::B(bd_cur), mtl::Arg::V(n8d)};
                ds.push_back(std::move(d));
            }
            {
                mtl::Dispatch d; d.p = &p_rms_norm; d.grid[0] = 8; d.tg[0] = 256;
                d.args = {mtl::Arg::B(bd_cur), mod->dw(lp + ".post_attention_layernorm.weight"), mtl::Arg::B(bd_h), mtl::Arg::V(D)};
                ds.push_back(std::move(d));
            }
            if (use_mpp && use_dspark_f16) {
                push_f32_to_f16(ds, mtl::Arg::B(bd_h), mtl::Arg::B(b_mpp_x_f16), 8 * D, true);
                push_mpp_gemm(ds, mtl::Arg::B(w_dsp_g_f16[il]), mtl::Arg::B(b_mpp_x_f16), mtl::Arg::B(bd_mg), 8, 9216, D, 9216, true);
                push_mpp_gemm(ds, mtl::Arg::B(w_dsp_u_f16[il]), mtl::Arg::B(b_mpp_x_f16), mtl::Arg::B(bd_mu), 8, 9216, D, 9216, false);
            } else {
                push_dspark_linear(ds, lp + ".mlp.gate_proj.weight", mtl::Arg::B(bd_h), mtl::Arg::B(bd_mg), 8, true);
                push_dspark_linear(ds, lp + ".mlp.up_proj.weight", mtl::Arg::B(bd_h), mtl::Arg::B(bd_mu), 8, false);
            }
            {
                int n8i = 8 * 9216;
                mtl::Dispatch d; d.p = &p_dsp_swiglu; d.grid[0] = (uint32_t)((n8i + 255) / 256); d.tg[0] = 256;
                d.args = {mtl::Arg::B(bd_mg), mtl::Arg::B(bd_mu), mtl::Arg::B(bd_mh), mtl::Arg::V(n8i)};
                ds.push_back(std::move(d));
            }
            if (use_mpp && use_dspark_f16) {
                push_f32_to_f16(ds, mtl::Arg::B(bd_mh), mtl::Arg::B(b_mpp_x_f16), 8 * 9216, true);
                push_mpp_gemm(ds, mtl::Arg::B(w_dsp_d_f16[il]), mtl::Arg::B(b_mpp_x_f16), mtl::Arg::B(bd_proj), 8, D, 9216, D, true);
            } else {
                push_dspark_linear(ds, lp + ".mlp.down_proj.weight", mtl::Arg::B(bd_mh), mtl::Arg::B(bd_proj), 8);
            }
            {
                int n8d = 8 * D;
                mtl::Dispatch d; d.p = &p_add; d.grid[0] = (uint32_t)((n8d + 255) / 256); d.tg[0] = 256;
                d.args = {mtl::Arg::B(bd_cur), mtl::Arg::B(bd_proj), mtl::Arg::B(bd_cur), mtl::Arg::V(n8d)};
                ds.push_back(std::move(d));
            }
        }
        {
            mtl::Dispatch d; d.p = &p_rms_norm; d.grid[0] = 8; d.tg[0] = 256;
            d.args = {mtl::Arg::B(bd_cur), mod->dw("dspark.norm.weight"), mtl::Arg::B(bd_cur), mtl::Arg::V(D)};
            ds.push_back(std::move(d));
        }
        {
            mtl::Dispatch db;
            db.p = &p_dsp_add_bias7; db.grid[0] = (uint32_t)max_depth; db.tg[0] = 256;
            db.args = {mtl::Arg::B(bd_cur), mod->dw("dspark.markov_head.hidden_out.bias"), mtl::Arg::B(bd_h)};
            ds.push_back(std::move(db));
        }
        push_trunk_linear(ds, "model.llm.unembed.weight", mtl::Arg::B(bd_h), mtl::Arg::B(b_logits), max_depth, V);

        // 2. Depth s = 1: single beam -> Top-4 -> seeds 4 parallel beams + pool[0..3]!
        const auto& mw1_ti = mod->man.get_d("dspark.markov_head.markov_w1.weight");
        {
            int tidx0 = 0, s1 = 1;
            mtl::Dispatch d;
            d.grid[0] = (5120 + 255) / 256; d.tg[0] = 256;
            if (mw1_ti.fmt == FMT_BF16) {
                d.p = &p_dsp_mjoint_tree_bf16;
                d.args = {mtl::Arg::B(bd_tree_states, 0), mod->dw("dspark.markov_head.markov_w1.weight"),
                          mtl::Arg::B(bd_cur), mtl::Arg::B(dsp_frnn_slot, (size_t)slot * D * 4),
                          mtl::Arg::B(bd_tok_chain), mtl::Arg::B(bd_joint), mtl::Arg::V(tidx0), mtl::Arg::V(s1)};
            } else {
                d.p = &p_dsp_mjoint_tree_q8;
                d.args = {mtl::Arg::B(bd_tree_states, 0), mod->dw("dspark.markov_head.markov_w1.weight"),
                          mtl::Arg::B(bd_cur), mtl::Arg::B(dsp_frnn_slot, (size_t)slot * D * 4),
                          mtl::Arg::B(bd_tok_chain), mtl::Arg::B(bd_joint), mtl::Arg::V(tidx0), mtl::Arg::V(s1),
                          mtl::Arg::V(c.vocab_padded)};
            }
            ds.push_back(std::move(d));
            push_dspark_linear(ds, "dspark.markov_head.rnn_proj.weight", mtl::Arg::B(bd_joint), mtl::Arg::B(bd_rproj), 1);
            {
                mtl::Dispatch drnn; drnn.p = &p_dsp_mrnn_tree; drnn.grid[0] = 1; drnn.tg[0] = 256;
                drnn.args = {mtl::Arg::B(bd_rproj), mod->dw("dspark.markov_head.rnn_proj.bias"),
                             mtl::Arg::B(bd_tree_states, 0), mtl::Arg::B(bd_tree_states, 256ul * 4), mtl::Arg::B(bd_latent)};
                ds.push_back(std::move(drnn));
            }
            {
                mtl::Dispatch dm; dm.p = &p_dsp_meff_top4_q8; dm.grid[0] = (uint32_t)nparts; dm.tg[0] = 256;
                dm.args = {mtl::Arg::B(b_logits, 0), mtl::Arg::B(bd_meff_sc), mtl::Arg::B(bd_meff_q),
                           mtl::Arg::B(bd_latent), mtl::Arg::B(bd_part_val), mtl::Arg::B(bd_part_idx), mtl::Arg::V(V)};
                ds.push_back(std::move(dm));
            }
            {
                mtl::Dispatch di; di.p = &p_dsp_beam4_init_s1; di.grid[0] = 1; di.tg[0] = 256;
                di.args = {mtl::Arg::B(bd_part_val), mtl::Arg::B(bd_part_idx),
                           mtl::Arg::B(bd_tree_states, 256ul * 4), mtl::Arg::B(bd_beam_st_in),
                           mtl::Arg::B(bd_beam_toks), mtl::Arg::B(bd_beam_logp), mtl::Arg::B(bd_beam_pidx),
                           mtl::Arg::B(bd_beam_pool), mtl::Arg::V(nparts)};
                ds.push_back(std::move(di));
                push_vsl_remap(ds, mtl::Arg::B(bd_beam_toks), 4);
            }
        }

        // 3. Depths s = 2..max_depth: W=4 parallel beams in ONE shared-DRAM M_eff pass per depth!
        for (int s = 2; s <= max_depth; ++s) {
            {
                mtl::Dispatch dj;
                dj.grid[0] = (5120 + 255) / 256; dj.grid[1] = 4; dj.tg[0] = 256;
                if (mw1_ti.fmt == FMT_BF16) {
                    dj.p = &p_dsp_mjoint_beam4_bf16;
                    dj.args = {mtl::Arg::B(bd_beam_st_in), mod->dw("dspark.markov_head.markov_w1.weight"),
                               mtl::Arg::B(bd_cur), mtl::Arg::B(dsp_frnn_slot, (size_t)slot * D * 4),
                               mtl::Arg::B(bd_beam_toks), mtl::Arg::B(bd_beam_joint), mtl::Arg::V(s)};
                } else {
                    dj.p = &p_dsp_mjoint_beam4_q8;
                    dj.args = {mtl::Arg::B(bd_beam_st_in), mod->dw("dspark.markov_head.markov_w1.weight"),
                               mtl::Arg::B(bd_cur), mtl::Arg::B(dsp_frnn_slot, (size_t)slot * D * 4),
                               mtl::Arg::B(bd_beam_toks), mtl::Arg::B(bd_beam_joint), mtl::Arg::V(s),
                               mtl::Arg::V(c.vocab_padded)};
                }
                ds.push_back(std::move(dj));
            }
            push_dspark_linear(ds, "dspark.markov_head.rnn_proj.weight", mtl::Arg::B(bd_beam_joint), mtl::Arg::B(bd_beam_rproj), 4);
            {
                mtl::Dispatch dr; dr.p = &p_dsp_mrnn_beam4; dr.grid[0] = 4; dr.tg[0] = 256;
                dr.args = {mtl::Arg::B(bd_beam_rproj), mod->dw("dspark.markov_head.rnn_proj.bias"),
                           mtl::Arg::B(bd_beam_st_in), mtl::Arg::B(bd_beam_st_out), mtl::Arg::B(bd_beam_lat)};
                ds.push_back(std::move(dr));
            }
            {
                const size_t boff = (size_t)(s - 1) * (size_t)V * sizeof(float);
                mtl::Dispatch dm; dm.p = &p_dsp_meff_beam4_top2_q8; dm.grid[0] = (uint32_t)nparts; dm.tg[0] = 256;
                dm.args = {mtl::Arg::B(b_logits, boff), mtl::Arg::B(bd_meff_sc), mtl::Arg::B(bd_meff_q),
                           mtl::Arg::B(bd_beam_lat), mtl::Arg::B(bd_part_val), mtl::Arg::B(bd_part_idx),
                           mtl::Arg::V(V), mtl::Arg::V(nparts)};
                ds.push_back(std::move(dm));
            }
            {
                mtl::Dispatch dsel; dsel.p = &p_dsp_beam4_select; dsel.grid[0] = 1; dsel.tg[0] = 256;
                dsel.args = {mtl::Arg::B(bd_part_val), mtl::Arg::B(bd_part_idx),
                             mtl::Arg::B(bd_beam_st_out), mtl::Arg::B(bd_beam_st_in),
                             mtl::Arg::B(bd_beam_toks), mtl::Arg::B(bd_beam_logp), mtl::Arg::B(bd_beam_pidx),
                             mtl::Arg::B(bd_beam_pool), mtl::Arg::V(s), mtl::Arg::V(nparts)};
                ds.push_back(std::move(dsel));
                // crop-row -> original ids for the next depth's markov row lookups. The pool entries
                // the extraction reads on the host are converted there instead (they are written by
                // this same kernel from the un-remapped keys, so host conversion is the only correct
                // point for them — see the pool read below).
                push_vsl_remap(ds, mtl::Arg::B(bd_beam_toks), 4);
            }
        }

        // Execute ENTIRE W=4 Beam Search in ONE single Metal command buffer!
        {
            static double acc = 0; static long nn = 0;
            const double g = tl_run_graph(ds) * 1e3;
            if (std::getenv("INK_TPROF")) {
                acc += g;
                if (++nn % 32 == 0) std::fprintf(stderr, "[ink TPROF] beam_tree draft gpu=%.2fms (n=%ld)\n", acc / nn, nn);
            }
        }

        // 4. CPU Sparse-MoE Bayes-Optimal Connected Tree Extraction (< 3 us!)
        const int n_pool = 4 + (max_depth - 1) * 8;
        const auto* pool = bd_beam_pool.as<DspPoolNodeHost>();
        std::vector<int> order(n_pool);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return pool[a].logp > pool[b].logp;
        });

        // Build maximal valid connected tree up to max_budget, tracking exact per-node expected probability!
        std::vector<int> pool_to_node(n_pool, -1);
        std::vector<int32_t> cand_tok = {anchor_tok};
        std::vector<int32_t> cand_par = {-1};
        std::vector<int32_t> cand_dep = {0};
        std::vector<double>  cand_p   = {1.0};
        for (int pidx : order) {
            if ((int)cand_tok.size() >= max_budget) break;
            const auto& pn = pool[pidx];
            if (pn.logp < -12.0f) break;
            // vocab-shortlist: pool tokens are cropped-unembed rows written by beam4_select from the
            // un-remapped keys (the in-graph remap only fixes bd_beam_toks for the next depth's markov
            // lookups). Convert exactly once, here at the single read point.
            const int32_t pn_tok = vsl.active ? vsl.map(pn.tok) : pn.tok;
            const int par_node = (pn.parent_pool < 0) ? 0 : pool_to_node[pn.parent_pool];
            if (par_node < 0) continue;  // parent not yet added (should never happen by strict logp monotonicity)
            bool dup = false;
            for (int k = par_node + 1; k < (int)cand_tok.size(); ++k) {
                if (cand_par[k] == par_node && cand_tok[k] == pn_tok) {
                    pool_to_node[pidx] = k;
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            const int nid = (int)cand_tok.size();
            pool_to_node[pidx] = nid;
            cand_tok.push_back(pn_tok);
            cand_par.push_back(par_node);
            cand_dep.push_back(pn.depth);
            cand_p.push_back(std::exp((double)pn.logp));
        }

        int best_M = (int)cand_tok.size();
        const bool is_bf16_trunk = (mod->man.get("model.llm.layers.0.attn.wq_du.weight").fmt == FMT_BF16);
        const bool is_sq10 = (mod->man.build.find("10") != std::string::npos);
        // Hardware-calibrated verify latency T_ver(M) in ms (Apple M5 Max measured on real prompts!)
        // Calibrated on THIS machine (M6 24GB, SQ-10 fp8, locked residency, 2026-11-27 passlog):
        // linear verify cost(M) ~= 25 + 10.5*(M-1) ms; tree verify at M=8 ~76-87ms.
        // The previous constants were for an M5 Max and underestimated cost by ~2x,
        // causing systematically oversized trees. INK_TVER_BASE/INK_TVER_MARG/INK_TDRAFT override.
        static const double tv_base = [] { const char* e = std::getenv("INK_TVER_BASE"); return e ? atof(e) : 25.0; }();
        static const double tv_marg = [] { const char* e = std::getenv("INK_TVER_MARG"); return e ? atof(e) : 12.0; }();
        static const double tdraft  = [] { const char* e = std::getenv("INK_TDRAFT");  return e ? atof(e) : 9.0; }();
        auto t_ver_ms = [&](int M) -> double {
            if (is_apple10) {
                if (is_sq10) return tv_base + tv_marg * (M - 1);
                const double t1 = is_bf16_trunk ? 17.0 : 14.4;
                const double uexp = 128.0 * (1.0 - std::pow(15.0 / 16.0, (double)M));
                const double base = is_bf16_trunk ? 12.6 : 10.6;
                const double moe_per_e = is_bf16_trunk ? 0.38 : 0.43;
                const double trunk_extra = (M >= 5) ? (is_bf16_trunk ? 2.0 : 4.2)
                                         : (M >= 4 && is_bf16_trunk) ? 2.0
                                         : ((M - 1) * (is_bf16_trunk ? 0.75 : 1.35));
                return std::max(t1, base + trunk_extra + moe_per_e * uexp + (M > 8 ? 2.2 : 0.0));
            } else {
                // Apple M4 (120 GB/s): steeper MoE bandwidth scaling
                const double uexp = 128.0 * (1.0 - std::pow(15.0 / 16.0, (double)M));
                return 34.0 + 1.85 * uexp;
            }
        };
        const double t_draft = is_apple10 ? (is_sq10 ? tdraft : (is_bf16_trunk ? 4.5 : 4.0)) : 14.0;
        const double plain_tps = 1.0 / t_ver_ms(1);

        if (dynamic_bayes && (int)cand_tok.size() >= 2) {
            double best_tps = -1.0;
            double cum_e = 1.0;
            for (int m = 2; m <= (int)cand_tok.size(); ++m) {
                cum_e += cand_p[m - 1];
                // Check if prefix [0..m-1] is linear (saves 0.4 ms commit overhead!)
                bool lin_m = true;
                for (int i = 1; i < m; ++i) if (cand_par[i] != i - 1) { lin_m = false; break; }
                const double c_ovh = lin_m ? 0.08 : 0.45;
                const double tps = cum_e / (t_draft + t_ver_ms(m) + c_ovh);
                if (tps > best_tps) {
                    best_tps = tps;
                    best_M = m;
                }
            }
            out.expected_gain = (float)(best_tps / plain_tps);
        }

        out.M = best_M;
        out.tok_ids.assign(cand_tok.begin(), cand_tok.begin() + best_M);
        out.parents.assign(cand_par.begin(), cand_par.begin() + best_M);
        out.depths.assign(cand_dep.begin(), cand_dep.begin() + best_M);
        out.anc_masks.resize(best_M);
        out.anc_masks[0] = 1u;
        out.is_linear = true;
        for (int i = 1; i < best_M; ++i) {
            out.anc_masks[i] = out.anc_masks[out.parents[i]] | (1u << i);
            if (out.parents[i] != i - 1) out.is_linear = false;
        }
        return out.M;
    }

    bool compile_shaders(const std::string& kernel_dir, std::string& err);

    // Load a folded ctrlgate pass-bias table (safetensors, one fp32 tensor
    // `bias` [4,12,2,2,2304] in the training bank layout) into b_ctrlgate_bias.
    // Minimal reader: this file never contains anything else, so a strict
    // schema check is the right validation. Returns false with `err` set on
    // any deviation - the caller (init) treats it as fatal because the user
    // explicitly asked for the bias.
    bool load_ctrlgate_bias(const std::string& path, std::string& err) {
        constexpr size_t kNumel = (size_t)4 * 12 * 2 * 2 * 2304;
        constexpr size_t kBytes = kNumel * 4;
        std::ifstream f(path, std::ios::binary);
        if (!f) { err = "cannot open " + path; return false; }
        uint64_t hlen = 0;
        if (!f.read(reinterpret_cast<char*>(&hlen), 8) || hlen == 0 || hlen > (1u << 20)) {
            err = path + ": bad safetensors header length";
            return false;
        }
        std::string hjson((size_t)hlen, '\0');
        if (!f.read(hjson.data(), (std::streamsize)hlen)) {
            err = path + ": short header read";
            return false;
        }
        hy4::JVal root;
        try {
            root = hy4::JsonParser(hjson.data(), hjson.size()).parse();
        } catch (const std::exception& e) {
            err = path + std::string(": header JSON parse failed: ") + e.what();
            return false;
        }
        const hy4::JVal* info = root.get("bias");
        if (!info) { err = path + ": missing tensor 'bias'"; return false; }
        const hy4::JVal* dt = info->get("dtype");
        if (!dt || dt->str() != "F32") {
            err = path + ": bias dtype must be F32 (use terminal/tools/ctrlgate_fold.py)";
            return false;
        }
        const hy4::JVal* sh = info->get("shape");
        const int want_shape[5] = {4, 12, 2, 2, 2304};
        if (!sh || sh->size() != 5) { err = path + ": bias shape rank != 5"; return false; }
        for (int i = 0; i < 5; ++i) {
            if ((*sh)[i].i() != want_shape[i]) {
                err = path + ": bias shape mismatch (want [4,12,2,2,2304]; "
                      "the bank has 12 loop layers - physical 6..17 - not 18)";
                return false;
            }
        }
        const hy4::JVal* offs = info->get("data_offsets");
        if (!offs || offs->size() != 2 || (uint64_t)((*offs)[1].i() - (*offs)[0].i()) != kBytes) {
            err = path + ": bias data size mismatch";
            return false;
        }
        const uint64_t begin = (uint64_t)(*offs)[0].i();
        f.seekg((std::streamoff)(8 + hlen + begin), std::ios::beg);
        if (!f.read(reinterpret_cast<char*>(b_ctrlgate_bias.ptr), (std::streamsize)kBytes)) {
            err = path + ": short bias data read";
            return false;
        }
        // witness: one line on stderr, once per process
        const float* bf = reinterpret_cast<const float*>(b_ctrlgate_bias.ptr);
        float amax = 0.0f;
        size_t nonzero = 0;
        for (size_t i = 0; i < kNumel; ++i) {
            const float a = std::fabs(bf[i]);
            if (a > amax) amax = a;
            if (bf[i] != 0.0f) ++nonzero;
        }
        std::fprintf(stderr, "[ink ctrlgate] pass-bias loaded: %s "
                     "([4,12,2,2,2304] fp32, |b|max=%.6f nonzero=%zu/%zu)\n",
                     path.c_str(), (double)amax, nonzero, kNumel);
        if (nonzero == 0) {
            std::fprintf(stderr, "[ink ctrlgate] WARNING: all-zero bias table "
                         "(identity adapter) - output identical to baseline\n");
        }
        has_ctrlgate_bias = 1;
        return true;
    }

    // Load the LoopBridge KV fold maps from the adapter sidecar safetensors. Expected keys
    // (v2-48m export, fp32): kv_maps.k_loop.2 [2,2,3,8,128,128], kv_maps.v_loop.2 same,
    // kv_maps.k_post.2 [1,8,128,128], kv_maps.v_post.2 same — see fold_ref.py for the math
    // contract. Loop maps are transposed at load time from the training layout [k][off][p]
    // [h][o][i] (out = in @ W, output row o) into [k][off][p][h][i][o] so each output-channel
    // thread of the fold kernel streams one contiguous weight column; post maps likewise
    // [h][o][i] -> [h][i][o]. Any schema deviation is fatal to init (explicit opt-in).
    bool load_loopbridge_adapter(const std::string& path, std::string& err) {
        std::ifstream f(path, std::ios::binary);
        if (!f) { err = "cannot open " + path; return false; }
        uint64_t hlen = 0;
        if (!f.read(reinterpret_cast<char*>(&hlen), 8) || hlen == 0 || hlen > (1u << 24)) {
            err = path + ": bad safetensors header length";
            return false;
        }
        std::string hjson((size_t)hlen, '\0');
        if (!f.read(hjson.data(), (std::streamsize)hlen)) {
            err = path + ": short header read";
            return false;
        }
        hy4::JVal root;
        try {
            root = hy4::JsonParser(hjson.data(), hjson.size()).parse();
        } catch (const std::exception& e) {
            err = path + std::string(": header JSON parse failed: ") + e.what();
            return false;
        }
        // fetch one tensor payload into a host fp32 vector after strict schema validation
        auto fetch = [&](const char* key, const std::vector<int64_t>& want_shape,
                         std::vector<float>& out) -> bool {
            const hy4::JVal* info = root.get(key);
            if (!info) { err = std::string(path) + ": missing tensor '" + key + "'"; return false; }
            const hy4::JVal* dt = info->get("dtype");
            if (!dt || dt->str() != "F32") {
                err = std::string(path) + ": " + key + " dtype must be F32";
                return false;
            }
            const hy4::JVal* sh = info->get("shape");
            if (!sh || sh->size() != (int)want_shape.size()) {
                err = std::string(path) + ": " + key + " rank mismatch";
                return false;
            }
            size_t numel = 1;
            for (size_t i = 0; i < want_shape.size(); ++i) {
                if ((*sh)[(int)i].i() != want_shape[i]) {
                    err = std::string(path) + ": " + key + " shape mismatch";
                    return false;
                }
                numel *= (size_t)want_shape[i];
            }
            const hy4::JVal* offs = info->get("data_offsets");
            if (!offs || offs->size() != 2 || (uint64_t)((*offs)[1].i() - (*offs)[0].i()) != numel * 4) {
                err = std::string(path) + ": " + key + " data size mismatch";
                return false;
            }
            const uint64_t begin = (uint64_t)(*offs)[0].i();
            out.resize(numel);
            f.seekg((std::streamoff)(8 + hlen + begin), std::ios::beg);
            if (!f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)(numel * 4))) {
                err = std::string(path) + ": short data read for " + key;
                return false;
            }
            return true;
        };

        constexpr int H = 8, DD = 128;
        constexpr size_t kLoopNumel = (size_t)2 * 2 * 3 * H * DD * DD;   // 6,291,456
        constexpr size_t kPostNumel = (size_t)1 * H * DD * DD;           // 131,072
        std::vector<float> kl, vl, kp, vp;
        if (!fetch("kv_maps.k_loop.2", {2, 2, 3, 8, 128, 128}, kl)) return false;
        if (!fetch("kv_maps.v_loop.2", {2, 2, 3, 8, 128, 128}, vl)) return false;
        if (!fetch("kv_maps.k_post.2", {1, 8, 128, 128}, kp)) return false;
        if (!fetch("kv_maps.v_post.2", {1, 8, 128, 128}, vp)) return false;

        b_lb_kloop = cx->alloc(kLoopNumel * 4);
        b_lb_vloop = cx->alloc(kLoopNumel * 4);
        b_lb_kpost = cx->alloc(kPostNumel * 4);
        b_lb_vpost = cx->alloc(kPostNumel * 4);
        // transpose loop maps: src [k][off][p][h][o][i] -> dst [k][off][p][h][i][o]
        auto transpose_loop = [&](const std::vector<float>& src, mtl::Buffer& dst) {
            float* d = dst.as<float>();
            for (int k = 0; k < 2; ++k)
                for (int off = 0; off < 2; ++off)
                    for (int p = 0; p < 3; ++p)
                        for (int h = 0; h < H; ++h)
                            for (int o = 0; o < DD; ++o)
                                for (int i = 0; i < DD; ++i) {
                                    const size_t sidx = ((((size_t)(k * 2 + off) * 3 + p) * H + h) * DD + o) * DD + i;
                                    const size_t didx = ((((size_t)(k * 2 + off) * 3 + p) * H + h) * DD + i) * DD + o;
                                    d[didx] = src[sidx];
                                }
        };
        transpose_loop(kl, b_lb_kloop);
        transpose_loop(vl, b_lb_vloop);
        // transpose post maps: src [1][h][o][i] -> dst [h][i][o]
        auto transpose_post = [&](const std::vector<float>& src, mtl::Buffer& dst) {
            float* d = dst.as<float>();
            for (int h = 0; h < H; ++h)
                for (int o = 0; o < DD; ++o)
                    for (int i = 0; i < DD; ++i) {
                        const size_t sidx = ((size_t)h * DD + o) * DD + i;
                        const size_t didx = ((size_t)h * DD + i) * DD + o;
                        d[didx] = src[sidx];
                    }
        };
        transpose_post(kp, b_lb_kpost);
        transpose_post(vp, b_lb_vpost);

        // ---------------- Cut-2: decode LoRA / router / gate / query deltas ----------------
        // Semantics: refs/loopbridge/inkling/model.py ToggleLoRALinear (out += (B@(A@x))),
        // ToggleRouterDelta (logits += x @ ΔW), ToggleQueryDelta (q += Δq) — all fp32,
        // decode-only. Applied to physical layers 6..23 (adapt_pre_loop=false in the
        // training config); prelude layers 0..5 keep base weights on every step.
        b_lb_z = cx->alloc((size_t)max_batch * 768 * 4);

        // per-layer contiguous blobs over physical layers 6..23 (index lix = ip - 6)
        b_lb_wpre_a  = cx->alloc(18 * kLbWpreAFloats * 4);
        b_lb_wpre_b  = cx->alloc(18 * kLbWpreBFloats * 4);
        b_lb_wolin_a = cx->alloc(18 * kLbWolinAFloats * 4);
        b_lb_wolin_b = cx->alloc(18 * kLbWolinBFloats * 4);
        b_lb_router  = cx->alloc(18 * kLbRouterFloats * 4);
        b_lb_gate_a  = cx->alloc(12 * kLbGateAFloats * 4);
        b_lb_gate_b  = cx->alloc(12 * kLbGateBFloats * 4);

        auto copy_into = [&](std::vector<float>& dst, size_t off, const std::vector<float>& src) {
            std::memcpy(dst.data() + off, src.data(), src.size() * 4);
        };
        // staging vectors (host), then one memcpy into the device-shared blobs per tensor class
        std::vector<float> wpre_a(18 * kLbWpreAFloats, 0.0f), wpre_b(18 * kLbWpreBFloats, 0.0f);
        std::vector<float> wolin_a(18 * kLbWolinAFloats, 0.0f), wolin_b(18 * kLbWolinBFloats, 0.0f);
        std::vector<float> wrouter(18 * kLbRouterFloats, 0.0f);
        std::vector<float> wgate_a(12 * kLbGateAFloats, 0.0f), wgate_b(12 * kLbGateBFloats, 0.0f);
        // merged-query staging: rows per layer depend on SWA(1)/global(3); sized below
        std::vector<float> attnq_merged, mlpq_merged;
        attnq_merged.reserve(18 * 3 * 2304);
        mlpq_merged.reserve(18 * 2304);
        // row-count bookkeeping so dispatch-time offsets match what we pack
        lb_attnq_rows.assign(24, 0);
        lb_attnq_off.assign(24, 0);

        for (int ip = 6; ip <= 23; ++ip) {
            const int lix = ip - 6;
            const std::string lp = "base.model.layers." + std::to_string(ip) + ".";
            std::vector<float> t;
            // ---- attention projection LoRAs (stage A rows concat: q,k,v,g,r) ----
            const char* akeys[5] = {"self_attn.q_proj.linear.lora_a", "self_attn.k_proj.linear.lora_a",
                                    "self_attn.v_proj.linear.lora_a", "self_attn.o_proj.gate_proj.lora_a",
                                    "self_attn.relative_position_bias.linear.lora_a"};
            const int64_t arows[5] = {128, 128, 128, 128, 16};
            size_t aoff = (size_t)lix * kLbWpreAFloats;
            int row0 = 0;
            for (int fi = 0; fi < 5; ++fi) {
                if (!fetch((lp + akeys[fi]).c_str(), {arows[fi], 2304}, t)) return false;
                copy_into(wpre_a, aoff + (size_t)row0 * 2304, t);
                row0 += (int)arows[fi];
            }
            // ---- stage B rows concat: qb[3072], kb[1024], vb[1024], gb[3072], rb[16] x 128 ----
            const char* bkeys[4] = {"self_attn.q_proj.linear.lora_b", "self_attn.k_proj.linear.lora_b",
                                    "self_attn.v_proj.linear.lora_b", "self_attn.o_proj.gate_proj.lora_b"};
            const int64_t brows[4] = {3072, 1024, 1024, 3072};
            size_t boff = (size_t)lix * kLbWpreBFloats;
            row0 = 0;
            for (int fi = 0; fi < 4; ++fi) {
                if (!fetch((lp + bkeys[fi]).c_str(), {brows[fi], 128}, t)) return false;
                copy_into(wpre_b, boff + (size_t)row0 * 128, t);
                row0 += (int)brows[fi];
            }
            // rel bias LoRA is rank 16: lora_b is [384 out rows, 16 rank cols]. The kernel's
            // stage-B rows expect 128 columns per row (zero-padded z tail contributes exact
            // zeros), so scatter each output row into a 128-wide padded row: cols 0..15 from
            // the adapter, 16..127 stay zero.
            if (!fetch((lp + "self_attn.relative_position_bias.linear.lora_b").c_str(), {384, 16}, t)) return false;
            for (int r = 0; r < 384; ++r) {
                std::memcpy(wpre_b.data() + boff + (size_t)(8192 + r) * 128, t.data() + (size_t)r * 16, 16 * 4);
            }
            // ---- o.linear LoRA (post-attention): a [128, 3072], b [2304, 128] ----
            if (!fetch((lp + "self_attn.o_proj.linear.lora_a").c_str(), {128, 3072}, t)) return false;
            copy_into(wolin_a, (size_t)lix * kLbWolinAFloats, t);
            if (!fetch((lp + "self_attn.o_proj.linear.lora_b").c_str(), {2304, 128}, t)) return false;
            copy_into(wolin_b, (size_t)lix * kLbWolinBFloats, t);
            // ---- router delta [128, 2304] ----
            if (!fetch((lp + "mlp.gate.delta_weight").c_str(), {128, 2304}, t)) return false;
            copy_into(wrouter, (size_t)lix * kLbRouterFloats, t);
            // ---- message-gate down_proj LoRAs (loop layers 6..17 only) ----
            if (ip < 18) {
                const int ci = ip - 6;
                const char* gn[4] = {"q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"};
                for (int g = 0; g < 4; ++g) {
                    if (!fetch((lp + gn[g] + ".down_proj.lora_a").c_str(), {16, 4608}, t)) return false;
                    copy_into(wgate_a, (size_t)ci * kLbGateAFloats + (size_t)g * 16 * 4608, t);
                    if (!fetch((lp + gn[g] + ".down_proj.lora_b").c_str(), {64, 16}, t)) return false;
                    copy_into(wgate_b, (size_t)ci * kLbGateBFloats + (size_t)g * 64 * 16, t);
                }
            }
            // ---- merged attention_input queries: base attn_queries.(ip-1) + delta ----
            {
                const std::string bn = "model.llm.attn_res.attn_queries." + std::to_string(ip - 1);
                const auto& ti = mod->man.get(bn);
                if (ti.fmt != FMT_F32) {
                    err = std::string("loopbridge: ") + bn + " must be F32 for exact query merge (got " + fmt_name(ti.fmt) + ")";
                    return false;
                }
                const int base_rows = (int)ti.rows();
                const bool glob = !mod->man.c.is_swa[ip];
                const int want_rows = glob ? 3 : 1;
                if (base_rows != want_rows) {
                    err = std::string("loopbridge: ") + bn + " row count mismatch (want " +
                          std::to_string(want_rows) + ", file has " + std::to_string(base_rows) + ")";
                    return false;
                }
                lb_attnq_rows[ip] = want_rows;
                lb_attnq_off[ip] = (int)(attnq_merged.size());
                const float* base_q = reinterpret_cast<const float*>(mod->sec1_ptr(bn));
                attnq_merged.insert(attnq_merged.end(), base_q, base_q + (size_t)want_rows * 2304);
                // delta: [2304] broadcast across query rows (SWA), or [3, 2304] per-query (global).
                // NOTE: the [3,2304] shape on L11/L17/L23 is PER-QUERY (q/k/v rows), not per-pass —
                // L23 is a single-copy coda layer with no pass dimension, so a per-pass reading
                // is impossible. Verified against ToggleQueryDelta: q_eff = query + delta_query
                // with identical shapes.
                if (glob) {
                    if (!fetch((lp + "attention_input.delta_query").c_str(), {3, 2304}, t)) return false;
                } else {
                    if (!fetch((lp + "attention_input.delta_query").c_str(), {2304}, t)) return false;
                }
                for (int r = 0; r < want_rows; ++r) {
                    const float* dq = t.data() + (glob ? (size_t)r * 2304 : 0);
                    float* dst = attnq_merged.data() + attnq_merged.size() - (size_t)want_rows * 2304 + (size_t)r * 2304;
                    for (int d = 0; d < 2304; ++d) dst[d] += dq[d];
                }
            }
            // ---- merged mlp_input query: base mlp_queries.ip + delta [2304] ----
            {
                const std::string bn = "model.llm.attn_res.mlp_queries." + std::to_string(ip);
                const auto& ti = mod->man.get(bn);
                if (ti.fmt != FMT_F32 || ti.rows() != 1) {
                    err = std::string("loopbridge: ") + bn + " must be F32 [1, 2304]";
                    return false;
                }
                const float* base_q = reinterpret_cast<const float*>(mod->sec1_ptr(bn));
                mlpq_merged.insert(mlpq_merged.end(), base_q, base_q + 2304);
                if (!fetch((lp + "mlp_input.delta_query").c_str(), {2304}, t)) return false;
                float* dst = mlpq_merged.data() + mlpq_merged.size() - 2304;
                for (int d = 0; d < 2304; ++d) dst[d] += t[d];
            }
        }
        std::memcpy(b_lb_wpre_a.ptr, wpre_a.data(), wpre_a.size() * 4);
        std::memcpy(b_lb_wpre_b.ptr, wpre_b.data(), wpre_b.size() * 4);
        std::memcpy(b_lb_wolin_a.ptr, wolin_a.data(), wolin_a.size() * 4);
        std::memcpy(b_lb_wolin_b.ptr, wolin_b.data(), wolin_b.size() * 4);
        std::memcpy(b_lb_router.ptr, wrouter.data(), wrouter.size() * 4);
        std::memcpy(b_lb_gate_a.ptr, wgate_a.data(), wgate_a.size() * 4);
        std::memcpy(b_lb_gate_b.ptr, wgate_b.data(), wgate_b.size() * 4);
        b_lb_attnq = cx->alloc(attnq_merged.size() * 4);
        std::memcpy(b_lb_attnq.ptr, attnq_merged.data(), attnq_merged.size() * 4);
        b_lb_mlpq = cx->alloc(mlpq_merged.size() * 4);
        std::memcpy(b_lb_mlpq.ptr, mlpq_merged.data(), mlpq_merged.size() * 4);

        // ---- merged output_query + message queries (global tables) ----
        {
            const std::string bn = "model.llm.attn_res.output_query";
            const auto& ti = mod->man.get(bn);
            if (ti.fmt != FMT_F32 || ti.rows() != 1) {
                err = "loopbridge: output_query must be F32 [1, 2304]";
                return false;
            }
            b_lb_outq = cx->alloc((size_t)2304 * 4);
            std::memcpy(b_lb_outq.ptr, mod->sec1_ptr(bn), 2304 * 4);
            std::vector<float> t;
            if (!fetch("base.model.final_input.delta_query", {2304}, t)) return false;
            float* dst = b_lb_outq.as<float>();
            for (int d = 0; d < 2304; ++d) dst[d] += t[d];
        }
        {
            // message queries are pre-stacked at model load into msg_queries_buf [12, 4, 2304]
            // in the kernel's consumption order; add the delta rowwise in the same order.
            if (mod->msg_queries_buf.ptr == nullptr) {
                err = "loopbridge: msg_queries_buf not prepared (model load order problem)";
                return false;
            }
            b_lb_msgq = cx->alloc((size_t)12 * 4 * 2304 * 4);
            std::memcpy(b_lb_msgq.ptr, mod->msg_queries_buf.ptr, (size_t)12 * 4 * 2304 * 4);
            std::vector<float> t;
            if (!fetch("base.model.message_input.delta_query", {12, 4, 2304}, t)) return false;
            float* dst = b_lb_msgq.as<float>();
            for (size_t i = 0; i < (size_t)12 * 4 * 2304; ++i) dst[i] += t[i];
        }

        std::fprintf(stderr, "[ink loopbridge] cut2 decode deltas loaded: 18 layers x (qkvog+rel+olin lora + router) "
                     "+ 12 loop layers x 4 message gates + merged attnres/message/output queries "
                     "(%.1f MiB fp32 total)\n",
                     (18.0 * (kLbWpreAFloats + kLbWpreBFloats + kLbWolinAFloats + kLbWolinBFloats + kLbRouterFloats)
                      + 12.0 * (kLbGateAFloats + kLbGateBFloats)
                      + attnq_merged.size() + mlpq_merged.size() + 2304 + 12.0 * 4 * 2304) * 4 / (1024.0 * 1024.0));

        float amax = 0.0f;
        size_t nonzero = 0;
        for (float x : kl) { amax = std::max(amax, std::fabs(x)); if (x != 0.0f) ++nonzero; }
        std::fprintf(stderr, "[ink loopbridge] adapter loaded: %s "
                     "(kv_maps k/v loop [2,2,3,8,128,128] + k/v post [1,8,128,128] fp32, %.1f MiB, "
                     "k_loop |w|max=%.6f nonzero=%zu/%zu)\n",
                     path.c_str(), 2.0 * (kLoopNumel + kPostNumel) * 4 / (1024.0 * 1024.0),
                     (double)amax, nonzero, kLoopNumel);
        if (nonzero == 0) {
            std::fprintf(stderr, "[ink loopbridge] WARNING: all-zero k_loop table "
                         "(identity fold) - decode output equals the training-free control\n");
        }
        has_loopbridge = 1;
        lb_adapter_path = path;
        return true;
    }

private:
    mtl::Pipeline p_copy_f32;
};

}  // namespace ink_metal
