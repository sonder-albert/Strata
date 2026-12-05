// ink_sparse_bitwise_check.cpp - GPU bitwise harness for the INK_MOE_SPARSE
// column-GEMV gu escape (D2): ink_moe_gu_sk23_sparse + ink_moe_gu_sk23_sparse_reduce.
//
// No .strata weights are loaded: expert bodies are synthesized byte-by-byte.
//
//   P1 EXACT-VALUE PROBES on the raw K-part partials (hpart, pre-SITU): crafted
//      bodies/x where the fp32 arithmetic collapses to association-independent
//      exactly-representable values. Pins the indexing contract — body layout,
//      group/superblock mapping, part split (grp 0..17 / 18..35), pid/ucnt/pair_list
//      wiring, eff scale assembly — with zero transcendental functions in the loop.
//      h_act structural-zero and col0-activation checks then pin the reduce wiring.
//   P2 ROW-INVARIANCE: the spec-decode plane contract (sparse-column-numerics.md
//      SS2): the same logical row (same x token, same expert) must yield bit-identical
//      h_act regardless of batch width, pairing position, and companions.
//      Implementation-independent: mismatches can only be genuine hazards.
//
// NOT tested here by design: bit-identity vs the production GEMV plane. The column
// chain's reduction geometry differs structurally from sk_w13_chunk_mm; cross-plane
// divergence is expected. The sparse plane is opt-in (INK_MOE_SPARSE) and re-baselines
// the output stream when enabled.
//
// pid contract: pair_list entries are flat pair ids = token_index*8 + slot (top_k=8),
// so tk = pid >> 3. h_act/hpart are indexed by pid globally — allocations must cover
// max_pid+1 rows, not the dense batch row count.
//
// Usage: ./ink_sparse_bitwise_check <dir containing ink_metal_codecs.metal>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "mtl_rt.h"

namespace {

constexpr int INTER = 1152, HID = 2304;

uint16_t f32_to_f16bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = int((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

struct ExpertDevHost {
    uint64_t body_off;
    uint32_t dn_off;
    uint8_t gu_code;
    uint8_t dn_code;
    uint16_t chunk_idx;
};
static_assert(sizeof(ExpertDevHost) == 16, "must match InkExpertDev");

struct Body {
    std::vector<uint8_t> b;
    int F;
    size_t sb_bytes;
    size_t rowb;
    size_t gu_off = 2304;
    size_t bytes;
    Body(int f) : F(f), sb_bytes(f == 2 ? 70 : 102), rowb(9ul * (f == 2 ? 70 : 102)),
                  bytes(2304 + 2304ul * 9ul * (f == 2 ? 70 : 102)) {
        b.assign(bytes, 0);
    }
    uint8_t* sq() { return b.data(); }
    uint8_t* row(size_t r) { return b.data() + gu_off + r * rowb; }
    uint8_t* sb(size_t r, int sbi) { return row(r) + (size_t)sbi * sb_bytes; }
    void set_scale(uint8_t* sblk, float d, const uint8_t u4[4]) {
        uint16_t h = f32_to_f16bits(d);
        sblk[0] = uint8_t(h & 0xFF); sblk[1] = uint8_t(h >> 8);
        for (int i = 0; i < 4; ++i) sblk[2 + i] = u4[i];
    }
    // lo2 code fill for one 8-weight group; hi plane byte for F=3 (8 hi bits of the group)
    void set_w8(size_t r, int grp, int cc, uint8_t lo2_bytes, uint8_t hi_plane) {
        const int sbi = grp >> 2;
        uint8_t* p = sb(r, sbi) + 6;
        const int col = (grp << 6) + (cc << 3);
        const int j = col & 255;
        p[j >> 2] = lo2_bytes;
        p[(j >> 2) + 1] = lo2_bytes;
        if (F == 3) p[64 + (j >> 3)] = hi_plane;
    }
};

float situ_act_host(float g, float u) {
    const float sig = 1.0f / (1.0f + std::exp(-g));
    const float g_act = 4.0f * std::tanh(std::min(std::max(g * 0.25f, -15.0f), 15.0f)) * sig;
    const float u_act = 25.0f * std::tanh(std::min(std::max(u * 0.04f, -15.0f), 15.0f));
    return g_act * u_act;
}

int cmp_f32(const char* what, const float* a, const float* b, size_t n, int& bad) {
    int mism = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t xa, xb;
        std::memcpy(&xa, &a[i], 4);
        std::memcpy(&xb, &b[i], 4);
        if (xa != xb) {
            if (mism < 5)
                printf("  MISMATCH %s elem %zu: got %.9g (0x%08x) ref %.9g (0x%08x)\n",
                       what, i, a[i], xa, b[i], xb);
            ++mism;
        }
    }
    bad += mism;
    return mism;
}

// production sparse kernel pair, one step. hpart/hpart sizing: 2 parts x cap_pairs x 2304 x 2 x f32
// hact sizing: cap_pairs x INTER f32. cap_pairs must exceed every pid used.
void run_sparse(mtl::Context& cx, mtl::Pipeline& pk, mtl::Pipeline& pr,
                mtl::Buffer& sec4, mtl::Buffer& exbuf, mtl::Buffer& xbuf,
                int nexp, const int* uexp, const int* uoff, const int* ucnt,
                const int* pairs, int total_pairs, int cap_pairs,
                mtl::Buffer& hpart, mtl::Buffer& hact) {
    mtl::Buffer ub = cx.alloc(4096), ob = cx.alloc(4096), cb = cx.alloc(4096),
                pb = cx.alloc(4096), mb = cx.alloc(4096);
    std::memcpy(ub.ptr, uexp, nexp * 4);
    std::memcpy(ob.ptr, uoff, nexp * 4);
    std::memcpy(cb.ptr, ucnt, nexp * 4);
    std::memcpy(pb.ptr, pairs, total_pairs * 4);
    std::memset(mb.ptr, 0, 4096);
    auto* meta = (uint32_t*)mb.ptr;
    meta[0] = uint32_t(nexp);
    meta[20] = 18u; meta[21] = uint32_t(nexp); meta[22] = 1u;
    meta[23] = 9u;  meta[24] = uint32_t(nexp); meta[25] = 1u;
    meta[26] = uint32_t(cap_pairs);

    std::vector<mtl::Dispatch> ds;
    {
        mtl::Dispatch d;
        d.barrier = true;
        d.p = &pk;
        d.grid[0] = 18; d.grid[1] = uint32_t(nexp);
        d.tg[0] = 128;
        d.args = {mtl::Arg::B(sec4), mtl::Arg::B(exbuf), mtl::Arg::B(xbuf),
                  mtl::Arg::B(ub), mtl::Arg::B(ob), mtl::Arg::B(cb),
                  mtl::Arg::B(pb), mtl::Arg::B(mb), mtl::Arg::B(hpart),
                  mtl::Arg::B(sec4), mtl::Arg::B(sec4), mtl::Arg::B(sec4)};
        ds.push_back(std::move(d));
    }
    {
        mtl::Dispatch d;
        d.barrier = true;
        d.p = &pr;
        d.grid[0] = 9; d.grid[1] = uint32_t(nexp);
        d.tg[0] = 128;
        d.args = {mtl::Arg::B(sec4), mtl::Arg::B(exbuf), mtl::Arg::B(xbuf),
                  mtl::Arg::B(ub), mtl::Arg::B(ob), mtl::Arg::B(cb),
                  mtl::Arg::B(pb), mtl::Arg::B(mb), mtl::Arg::B(hpart), mtl::Arg::B(hact),
                  mtl::Arg::B(sec4), mtl::Arg::B(sec4), mtl::Arg::B(sec4)};
        ds.push_back(std::move(d));
    }
    cx.run_graph(ds);
    cx.free(ub); cx.free(ob); cx.free(cb); cx.free(pb); cx.free(mb);
}

struct Alloc {
    mtl::Context& cx;
    mtl::Buffer sec4, exbuf, xbuf, hpart, hact;
    size_t hpart_elems;   // floats per part (cap_pairs*2304*2)
    int cap_pairs;
    Alloc(mtl::Context& c, const Body& body, uint8_t fcode, const std::vector<float>& x, int cap)
        : cx(c), cap_pairs(cap) {
        sec4 = cx.alloc((body.bytes + 4095) & ~(size_t)4095);
        std::memcpy(sec4.ptr, body.b.data(), body.bytes);
        ExpertDevHost ed{0, 0, fcode, fcode, 0};
        exbuf = cx.alloc(4096);
        std::memcpy(exbuf.ptr, &ed, sizeof ed);
        xbuf = cx.alloc((x.size() * 4 + 4095) & ~(size_t)4095);
        std::memcpy(xbuf.ptr, x.data(), x.size() * 4);
        hpart_elems = (size_t)cap * 2304 * 2;
        hpart = cx.alloc((2 * hpart_elems * 4 + 4095) & ~(size_t)4095);
        hact = cx.alloc(((size_t)cap * INTER * 4 + 4095) & ~(size_t)4095);
        std::memset(hact.ptr, 0xCC, (size_t)cap * INTER * 4);
    }
    ~Alloc() {
        cx.free(sec4); cx.free(exbuf); cx.free(xbuf); cx.free(hpart); cx.free(hact);
    }
    const float* part0() const { return (const float*)hpart.ptr; }
    const float* part1() const { return part0() + hpart_elems; }
    const float* acts() const { return (const float*)hact.ptr; }
};

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <metal dir>\n", argv[0]); return 2; }
    (void)argc;
    mtl::Context cx;
    printf("[sparse-check] device=%s\n", cx.device_name().c_str());
    std::string why;
    int lib = cx.compile_try({std::string(argv[1]) + "/ink_metal_codecs.metal"}, "", false, &why);
    if (lib < 0) { fprintf(stderr, "[sparse-check] MSL compile failed: %s\n", why.c_str()); return 2; }
    mtl::Pipeline pk = cx.pipeline(lib, "ink_moe_gu_sk23_sparse");
    mtl::Pipeline pr = cx.pipeline(lib, "ink_moe_gu_sk23_sparse_reduce");
    if (!pk.handle || !pr.handle) { fprintf(stderr, "sparse pipelines missing\n"); return 2; }

    int bad_total = 0;

    // ============ P1: exact-value probes on the raw partials (no transcendentals) ============
    for (int F : {2, 3}) {
        Body body(F);
        for (int i = 0; i < INTER; ++i) {
            uint16_t h = f32_to_f16bits(1.0f);
            body.sq()[2 * i] = uint8_t(h & 0xFF);
            body.sq()[2 * i + 1] = uint8_t(h >> 8);
        }
        // gate row of col 0 = gu row 0. superblock 0, group 0 (covers cols 0..63).
        // cc=0 group = cols 0..7. weights: lo2 code 3 in every slot -> kS2Lut[3]=1.5 each.
        uint8_t u4[4] = {255, 255, 255, 255};
        body.set_scale(body.sb(0, 0), 0.5f, u4);
        body.set_w8(0, 0, 0, 0xFF, 0x00);   // both lo bytes 0xFF: four 2-bit codes of 3 per byte
        // up row of col 0 = gu row 1: lo2 code 1 (=-0.5 base) in every slot -> 0x55 per byte
        body.set_scale(body.sb(1, 0), 0.5f, u4);
        body.set_w8(1, 0, 0, 0x55, 0x00);
        std::vector<float> x((size_t)HID * 8, 0.0f);
        for (int i = 0; i < 8; ++i) x[i] = 1.0f;   // token 0, cols 0..7

        Alloc a(cx, body, uint8_t(F), x, 16);
        int uexp[1] = {0}, uoff[1] = {0}, ucnt[1] = {1}, pairs[1] = {0};  // pid 0 -> tk 0
        run_sparse(cx, pk, pr, a.sec4, a.exbuf, a.xbuf, 1, uexp, uoff, ucnt, pairs, 1, 16, a.hpart, a.hact);

        // host fp32 replication of the exact chain (all ops IEEE-deterministic here):
        //   inv255 = fp32(1/255); u255 = 255.0f; uscale = fp32(u255*inv255)
        //   effg = fp32(0.5f * uscale)     [fp16(0.5) is exactly 0.5]
        //   F=2: weight = kS2Lut[3] = 1.5 -> per-weight contribution 1.5
        //   F=3 hi=0: weight = 1.5 + kS3Hi[0] = 1.5 - 2.0 = -0.5 (the S3 grid is
        //   sign-magnitude-ish: zero hi bits mean NEGATIVE offset, not zero!)
        //   dot chain order irrelevant: all summands equal and exact in fp32.
        //   sg0 = 8 * w; other cc/grp contribute exactly +0.0 (x zero beyond col 7)
        //   ag = fma(effg, sg0, 0.0f)      exact in both implementations
        const float inv255 = 1.0f / 255.0f;
        const float uscale = 255.0f * inv255;
        const float effg = 0.5f * uscale;
        const float w_eff = (F == 2) ? 1.5f : (1.5f - 2.0f);
        const float ag_ref = std::fma(effg, 8.0f * w_eff, 0.0f);

        int bad = 0;
        // gate partial of pid0 col0 in part0: layout [part][pid][outcol*2+{0=g,1=u}]
        const float g0 = a.part0()[(size_t)0 * 2304 * 2 + 0 * 2 + 0];
        const float u0 = a.part0()[(size_t)0 * 2304 * 2 + 0 * 2 + 1];
        {
            uint32_t xa, xb;
            std::memcpy(&xa, &g0, 4); std::memcpy(&xb, &ag_ref, 4);
            if (xa != xb) { printf("  P1 part0 gate partial: got %.9g (0x%08x) ref %.9g (0x%08x)\n", g0, xa, ag_ref, xb); ++bad; }
        }
        {
            // up: base -0.5 (F=2) or -0.5-2.0=-2.5 (F=3 hi=0); au = fma(effg, 8*w_up, 0)
            const float w_up = (F == 2) ? -0.5f : (-0.5f - 2.0f);
            const float au_ref = std::fma(effg, 8.0f * w_up, 0.0f);
            uint32_t xa, xb;
            std::memcpy(&xa, &u0, 4); std::memcpy(&xb, &au_ref, 4);
            if (xa != xb) { printf("  P1 part0 up partial: got %.9g (0x%08x) ref %.9g (0x%08x)\n", u0, xa, au_ref, xb); ++bad; }
        }
        // part1 must be exactly zero everywhere for pid0 (all its groups read x==0)
        for (int i = 0; i < 2304 * 2; ++i) {
            if (a.part1()[i] != 0.0f) { if (bad < 6) printf("  P1 part1 nonzero at %d: %.9g\n", i, a.part1()[i]); ++bad; break; }
        }
        // all other columns of part0 pid0 must be exactly zero
        for (int col = 1; col < 1152; ++col) {
            const float gv = a.part0()[col * 2], uv = a.part0()[col * 2 + 1];
            if (gv != 0.0f || uv != 0.0f) {
                if (bad < 6) printf("  P1 part0 col %d nonzero: g=%.9g u=%.9g\n", col, gv, uv);
                ++bad; break;
            }
        }
        // reduce wiring: gate+up both active at col0 -> h_act[0] nonzero (proves the row
        // is not dropped); cols>=1 exactly situ(0,0)=0. situ_act itself is unchanged
        // production code — the sparse plane only changes its inputs.
        const float* acts = a.acts();
        for (int col = 1; col < INTER; ++col) {
            if (acts[col] != 0.0f) { if (bad < 6) printf("  P1 hact col %d nonzero: %.9g\n", col, acts[col]); ++bad; break; }
        }
        if (acts[0] == 0.0f) { printf("  P1 hact col0 zero despite active gate+up (row lost)\n"); ++bad; }
        printf("[SPARSE-CHECK] P1-F%d-exact-partials+reduce-wire  mismatches=%d %s\n",
               F, bad, bad ? "FAIL" : "BITWISE-EXACT");
        bad_total += bad;
    }

    // ============ P1z: zero-x structural test — everything exactly situ(0,0)=0 ============
    {
        Body body(3);
        std::mt19937 rng(42);
        std::uniform_int_distribution<int> ub(0, 255);
        std::uniform_real_distribution<float> us(0.05f, 0.2f);
        for (int i = 0; i < INTER; ++i) {
            uint16_t h = f32_to_f16bits(1.0f);
            body.sq()[2 * i] = uint8_t(h & 0xFF);
            body.sq()[2 * i + 1] = uint8_t(h >> 8);
        }
        for (size_t r = 0; r < 2304; ++r)
            for (int sb = 0; sb < 9; ++sb) {
                uint8_t u4x[4] = {255, 255, 255, 255};
                body.set_scale(body.sb(r, sb), 0.25f, u4x);   // finite nonzero eff
                uint8_t* p = body.sb(r, sb) + 6;
                for (int j = 0; j < int(body.sb_bytes) - 6; ++j) p[j] = uint8_t(ub(rng));
            }
        (void)us;
        std::vector<float> x((size_t)HID * 8, 0.0f);
        Alloc a(cx, body, 3, x, 16);
        int uexp[1] = {0}, uoff[1] = {0}, ucnt[1] = {2}, pairs[2] = {0, 8};
        run_sparse(cx, pk, pr, a.sec4, a.exbuf, a.xbuf, 1, uexp, uoff, ucnt, pairs, 2, 16, a.hpart, a.hact);
        int bad = 0;
        // every output must be exactly situ_act(0,0): sigmoid(0)=0.5 but tanh(0)=0 -> product 0
        for (int pid : {0, 8}) {
            const float* rowp = a.acts() + (size_t)pid * INTER;
            for (int col = 0; col < INTER; ++col)
                if (rowp[col] != 0.0f) { if (bad < 4) printf("  P1z pid%d col%d nonzero: %.9g\n", pid, col, rowp[col]); ++bad; }
        }
        printf("[SPARSE-CHECK] P1z-zero-x-all-zero                mismatches=%d %s\n", bad, bad ? "FAIL" : "BITWISE-EXACT");
        bad_total += bad;
    }

    // ============ P2: row-invariance across batch width / pairing position ============
    for (int F : {2, 3}) {
        std::mt19937 rng(777 + F);
        Body body(F);
        std::uniform_real_distribution<float> us(0.05f, 0.2f);
        std::uniform_int_distribution<int> ub(0, 255);
        for (int i = 0; i < INTER; ++i) {
            uint16_t h = f32_to_f16bits(us(rng));
            body.sq()[2 * i] = uint8_t(h & 0xFF);
            body.sq()[2 * i + 1] = uint8_t(h >> 8);
        }
        for (size_t r = 0; r < 2304; ++r) {
            for (int sb = 0; sb < 9; ++sb) {
                uint8_t u4[4];
                for (int j = 0; j < 4; ++j) u4[j] = uint8_t(96 + ub(rng) % 96);
                body.set_scale(body.sb(r, sb), us(rng), u4);
                uint8_t* p = body.sb(r, sb) + 6;
                for (int j = 0; j < int(body.sb_bytes) - 6; ++j) p[j] = uint8_t(ub(rng));
            }
        }
        std::vector<float> x((size_t)HID * 8);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& v : x) v = nd(rng) * 0.5f;

        const int CAP = 32;
        Alloc a(cx, body, uint8_t(F), x, CAP);

        // probe token 1 -> pid 8; companions tokens 0,2,3 -> pids 0,16,24
        auto eval = [&](std::vector<int> pids) {
            int n = (int)pids.size();
            int uexp[1] = {0}, uoff[1] = {0}, ucnt[1] = {n};
            std::memset(a.hact.ptr, 0xCC, (size_t)CAP * INTER * 4);
            std::memset(a.hpart.ptr, 0xCC, 2 * a.hpart_elems * 4);
            run_sparse(cx, pk, pr, a.sec4, a.exbuf, a.xbuf, 1, uexp, uoff, ucnt, pids.data(), n, CAP, a.hpart, a.hact);
        };

        eval({8});
        std::vector<float> solo(a.acts() + (size_t)8 * INTER, a.acts() + (size_t)8 * INTER + INTER);
        eval({8, 0});
        std::vector<float> asfirst(a.acts() + (size_t)8 * INTER, a.acts() + (size_t)8 * INTER + INTER);
        eval({0, 8});
        std::vector<float> assecond(a.acts() + (size_t)8 * INTER, a.acts() + (size_t)8 * INTER + INTER);
        eval({0, 16, 8, 24});
        std::vector<float> aswide(a.acts() + (size_t)8 * INTER, a.acts() + (size_t)8 * INTER + INTER);
        eval({24, 16, 0, 8});
        std::vector<float> aswide2(a.acts() + (size_t)8 * INTER, a.acts() + (size_t)8 * INTER + INTER);
        eval({8, 16, 24});
        std::vector<float> asn3first(a.acts() + (size_t)8 * INTER, a.acts() + (size_t)8 * INTER + INTER);
        eval({0, 24, 8});
        std::vector<float> asn3tail(a.acts() + (size_t)8 * INTER, a.acts() + (size_t)8 * INTER + INTER);

        int bad = 0;
        cmp_f32("P2-solo-vs-paired-first", asfirst.data(), solo.data(), INTER, bad);
        cmp_f32("P2-solo-vs-paired-second", assecond.data(), solo.data(), INTER, bad);
        cmp_f32("P2-solo-vs-wide4", aswide.data(), solo.data(), INTER, bad);
        cmp_f32("P2-solo-vs-wide4-shuffled", aswide2.data(), solo.data(), INTER, bad);
        cmp_f32("P2-solo-vs-n3-pairfirst", asn3first.data(), solo.data(), INTER, bad);
        cmp_f32("P2-solo-vs-n3-oddtail", asn3tail.data(), solo.data(), INTER, bad);
        printf("[SPARSE-CHECK] P2-F%d-row-invariance              mismatches=%d %s\n",
               F, bad, bad ? "FAIL" : "BITWISE-EXACT");
        bad_total += bad;
    }

    printf("[sparse-check] %s\n", bad_total == 0 ? "PASS: all probes bitwise-exact" : "FAIL");
    return bad_total ? 1 : 0;
}
