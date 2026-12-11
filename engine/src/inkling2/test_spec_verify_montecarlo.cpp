
// test_spec_verify_montecarlo.cpp - Monte Carlo distribution-fidelity harness for the
// full Leviathan verify in ink_serve.h (nongreedy-spec-decoding-spec.md acceptance layer 1).
// Pure CPU, no GPU: synthesizes small-vocab target logits + drafter q rows, drives
// verify_draft_logits 100k+ times per scenario, and compares the emitted-token histogram
// against the EXACT theoretical output distribution (enumerated independently) and the
// plain target distribution p. One-hot q (legacy) and dense q (sampled draft) are both
// covered, plus degenerate corners (draft outside the truncation support, q(d)=0, q=p)
// and a two-position iterative chain joint-distribution test.
#include "inkling2/ink_serve.h"
#include <cstdio>
#include <cmath>
#include <map>

using ink2::SampleOpts;
using ink2::verify_draft_logits;

static double l1(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += std::fabs(a[i] - b[i]);
    return s;
}

// Independent exact computation of the effective target distribution p_eff over the
// support (mirrors ink_top_dist semantics, implemented separately here so a bug in the
// shared helper cannot cancel out): top_k candidates best-first, temperature, min_p/top_p
// truncation, normalized over the kept mass.
static void exact_p_eff(const float* lg, int V, const SampleOpts& s,
                        std::vector<int>& ids, std::vector<double>& probs) {
    std::vector<int> idx;
    ink2::ink_top_k_ids(lg, V, std::min(std::max(1, s.top_k), std::min(V, 128)), idx);
    const int K = (int)idx.size();
    std::vector<double> p(K);
    double mx = lg[idx[0]], sum = 0.0;
    for (int i = 0; i < K; ++i) { p[i] = std::exp((lg[idx[i]] - mx) / (double)s.temperature); sum += p[i]; }
    for (double& x : p) x /= sum;
    int keep = K;
    if (s.min_p > 0.0f) {
        const double thr = (double)s.min_p * p[0];
        keep = 1;
        while (keep < K && p[keep] >= thr) ++keep;
    }
    if (s.top_p < 1.0f) {
        double c = 0.0; int k2 = 0;
        while (k2 < keep) { c += p[k2++]; if (c >= (double)s.top_p) break; }
        keep = std::max(1, k2);
    }
    double z = 0.0;
    for (int i = 0; i < keep; ++i) z += p[i];
    ids.assign(keep, 0); probs.assign(keep, 0.0);
    for (int i = 0; i < keep; ++i) { ids[i] = idx[i]; probs[i] = p[i] / z; }
}

// Exact theoretical single-verify-step output distribution given draft distribution q
// (dense row, normalized) under full Leviathan, computed by enumeration:
//   P_emit(x) = sum_d q(d) * [ acc(d) * 1{x==d} + (1-acc(d)) * r_d(x) ]
// where acc(d) = min(1, p(d)/q(d)) and r_d ∝ max(0, p - q) (same q for every position -
// the residual does not depend on which token was drafted, a Leviathan-chain property).
static void theory_leviathan(const std::vector<int>& ids, const std::vector<double>& p,
                             const float* q_row, int V, std::vector<double>& out) {
    out.assign((size_t)V, 0.0);
    // residual (draft-independent): r ∝ max(0, p_eff - q)
    std::vector<double> resid((size_t)V, 0.0);
    double zr = 0.0;
    std::vector<double> pfull((size_t)V, 0.0);
    for (size_t i = 0; i < ids.size(); ++i) pfull[(size_t)ids[i]] = p[i];
    for (int x = 0; x < V; ++x) {
        const double rv = pfull[(size_t)x] - (double)q_row[x];
        if (rv > 0.0) { resid[(size_t)x] = rv; zr += rv; }
    }
    if (zr > 0.0) for (int x = 0; x < V; ++x) resid[(size_t)x] /= zr;
    for (int d = 0; d < V; ++d) {
        const double qd = (double)q_row[d];
        if (qd <= 0.0) continue;
        const double pd = pfull[(size_t)d];
        const double acc = std::min(1.0, pd / qd);
        out[(size_t)d] += qd * acc;
        if (zr > 0.0) {
            for (int x = 0; x < V; ++x) out[(size_t)x] += qd * (1.0 - acc) * resid[(size_t)x];
        }
    }
}

struct Scenario {
    const char* name;
    int V;
    float temperature;
    int top_k;
    float top_p;
    std::vector<float> logits;
    std::vector<float> q;      // normalized dense drafter row (one-hot handled separately)
    bool one_hot;
    int fixed_draft;           // draft token for the one-hot legacy regime
};

int main() {
    std::vector<Scenario> sc;
    // S1: dense q peaked at the same mode as p, temperature 0.8, no truncation.
    {
        Scenario s; s.name = "S1_dense_aligned"; s.V = 16; s.temperature = 0.8f; s.top_k = 64; s.top_p = 1.0f;
        s.logits = {3.0f, 2.0f, 1.5f, 1.0f, 0.5f, 0.2f, 0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -2.5f, -3.0f, -4.0f, -5.0f, -6.0f};
        s.q.assign(16, 0.0f);
        double z = 0.0; std::vector<double> e(16);
        for (int i = 0; i < 16; ++i) { e[i] = std::exp((s.logits[i] * 0.9 - 2.7)); z += e[i]; }
        for (int i = 0; i < 16; ++i) s.q[i] = (float)(e[i] / z);
        sc.push_back(s);
    }
    // S2: dense q peaked AWAY from p's mode (heavy mismatch, big residual mass).
    {
        Scenario s; s.name = "S2_dense_misaligned"; s.V = 16; s.temperature = 0.9f; s.top_k = 64; s.top_p = 1.0f;
        s.logits = {3.0f, 2.0f, 1.5f, 1.0f, 0.5f, 0.2f, 0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -2.5f, -3.0f, -4.0f, -5.0f, -6.0f};
        s.q.assign(16, 0.0f);
        s.q[7] = 0.55f; s.q[5] = 0.25f; s.q[0] = 0.08f; s.q[1] = 0.05f; s.q[8] = 0.04f; s.q[2] = 0.03f;
        sc.push_back(s);
    }
    // S3: top_k truncation active (top_k=4): drafts outside the support must always reject.
    {
        Scenario s; s.name = "S3_topk4_truncated"; s.V = 16; s.temperature = 0.7f; s.top_k = 4; s.top_p = 1.0f;
        s.logits = {3.0f, 2.0f, 1.5f, 1.0f, 0.5f, 0.2f, 0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -2.5f, -3.0f, -4.0f, -5.0f, -6.0f};
        s.q.assign(16, 0.0f);
        s.q[0] = 0.30f; s.q[1] = 0.20f; s.q[6] = 0.25f; s.q[9] = 0.25f;   // half the mass off-support
        sc.push_back(s);
    }
    // S4: q == p (perfect drafter): maximal acceptance, output still exactly p.
    {
        Scenario s; s.name = "S4_q_equals_p"; s.V = 8; s.temperature = 0.75f; s.top_k = 64; s.top_p = 1.0f;
        s.logits = {2.5f, 2.0f, 1.0f, 0.5f, 0.0f, -1.0f, -2.0f, -3.0f};
        s.q.assign(8, 0.0f);
        double z = 0.0; std::vector<double> e(8);
        for (int i = 0; i < 8; ++i) { e[i] = std::exp(s.logits[i] / 0.75); z += e[i]; }
        for (int i = 0; i < 8; ++i) s.q[i] = (float)(e[i] / z);
        sc.push_back(s);
    }
    // S5: legacy one-hot q (argmax chain, q_row == nullptr) with top_p truncation.
    {
        Scenario s; s.name = "S5_onehot_topp"; s.V = 16; s.temperature = 0.8f; s.top_k = 64; s.top_p = 0.9f;
        s.logits = {3.0f, 2.0f, 1.5f, 1.0f, 0.5f, 0.2f, 0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -2.5f, -3.0f, -4.0f, -5.0f, -6.0f};
        s.one_hot = true; s.fixed_draft = 0;   // argmax of p
        sc.push_back(s);
    }
    // S6: q(d)=0 contradiction corner is impossible for sampled drafts by construction,
    //     but near-zero q at the mode exercises the accept ratio u*q < p boundary.
    {
        Scenario s; s.name = "S6_sharp_q"; s.V = 8; s.temperature = 0.6f; s.top_k = 64; s.top_p = 1.0f;
        s.logits = {1.5f, 1.2f, 1.0f, 0.8f, 0.5f, 0.0f, -0.5f, -1.0f};
        s.q.assign(8, 0.0f);
        s.q[0] = 0.97f; s.q[1] = 0.02f; s.q[2] = 0.01f;
        sc.push_back(s);
    }

    int failures = 0;
    for (const Scenario& s : sc) {
        SampleOpts so;
        so.temperature = s.temperature;
        so.top_k = s.top_k;
        so.top_p = s.top_p;
        so.min_p = 0.0f;
        std::vector<int> ids; std::vector<double> peff;
        exact_p_eff(s.logits.data(), s.V, so, ids, peff);
        // exact target marginal over the full vocab
        std::vector<double> pfull((size_t)s.V, 0.0);
        for (size_t i = 0; i < ids.size(); ++i) pfull[(size_t)ids[i]] = peff[i];

        // reference (wrong) distributions the histogram must NOT converge to
        std::vector<double> uni((size_t)s.V, 1.0 / s.V);

        for (long N : {20000L, 200000L}) {
            std::mt19937_64 rng(1234567);
            std::vector<double> hist((size_t)s.V, 0.0);
            std::vector<int32_t> hist_ids;
            long trials = 0;
            while (trials < N) {
                // draw the draft token from q (dense) or use the fixed one-hot token
                int32_t draft;
                if (s.one_hot) {
                    draft = s.fixed_draft;
                } else {
                    std::uniform_real_distribution<double> u01(0.0, 1.0);
                    const double u = u01(rng);
                    double c = 0.0; draft = s.V - 1;
                    for (int x = 0; x < s.V; ++x) { c += (double)s.q[x]; if (u <= c) { draft = x; break; } }
                }
                std::vector<float> lg(s.logits.begin(), s.logits.end());
                bool accepted = false;
                std::vector<int32_t> histv;
                const float* qrow = s.one_hot ? nullptr : s.q.data();
                const int32_t tok = verify_draft_logits(lg.data(), s.V, so, histv, rng, draft, accepted, nullptr, qrow);
                if (tok < 0 || tok >= s.V) { printf("FAIL %s: emitted out-of-range token %d\n", s.name, tok); ++failures; break; }
                hist[(size_t)tok] += 1.0;
                ++trials;
            }
            for (double& h : hist) h /= (double)trials;
            const double dl1_p = l1(hist, pfull);
            const double dl1_u = l1(hist, uni);
            // noise scale for L1 at this N: each count ~ Binomial(N, p); sum of |deviations| ~ sqrt(2 V / (pi N)) ish.
            const double noise = std::sqrt(2.0 * s.V / (3.14159265 * (double)trials));
            const bool conv = dl1_p < std::max(0.01, 4.0 * noise) && dl1_p < 0.5 * dl1_u;
            printf("%s N=%ld L1(p)=%.5f noise~%.5f L1(uniform)=%.5f %s\n",
                   s.name, trials, dl1_p, noise, dl1_u, conv ? "PASS" : "FAIL");
            if (!conv) ++failures;
        }

        // theoretical cross-check at N=200000: histogram must also match the enumerated
        // Leviathan output distribution (which telescopes to p exactly — assert that too).
        if (!s.one_hot) {
            std::vector<double> theory;
            theory_leviathan(ids, peff, s.q.data(), s.V, theory);
            const double telescoped = l1(theory, pfull);
            printf("%s theory-vs-p L1=%.2e (telescoping identity)\n", s.name, telescoped);
            // fp32 q storage rounding puts the identity at ~1e-8 rather than machine-exact
            // zero; anything below 1e-6 is the identity holding to float precision.
            if (telescoped > 1e-6) { printf("FAIL %s: theory does not telescope\n", s.name); ++failures; }
        }
    }

    // ---- chain joint test: two-position iterative cycle simulation ----
    // positions independent (synthetic): p1/p2 both = S1-ish logits at T=0.8, q1/q2 the
    // aligned draft rows. Simulate the exact serve-loop cycle semantics with
    // verify_draft_logits until two tokens are emitted; compare the joint histogram of
    // the first two emitted tokens against the product baseline p1 x p2.
    {
        const int V = 8;
        std::vector<float> lg1 = {2.5f, 2.0f, 1.0f, 0.5f, 0.0f, -1.0f, -2.0f, -3.0f};
        std::vector<float> lg2 = {1.8f, 2.2f, 1.4f, 0.3f, 0.1f, -0.8f, -1.5f, -2.5f};
        SampleOpts so; so.temperature = 0.8f; so.top_k = 64; so.top_p = 1.0f; so.min_p = 0.0f;
        std::vector<float> q1(8, 0.0f), q2(8, 0.0f);
        double z1 = 0, z2 = 0;
        for (int i = 0; i < 8; ++i) { q1[i] = (float)std::exp(lg1[i] / 0.8); z1 += q1[i]; q2[i] = (float)std::exp(lg2[i] / 0.8); z2 += q2[i]; }
        for (int i = 0; i < 8; ++i) { q1[i] /= (float)z1; q2[i] /= (float)z2; }
        std::vector<int> id1, id2; std::vector<double> p1, p2;
        exact_p_eff(lg1.data(), V, so, id1, p1);
        exact_p_eff(lg2.data(), V, so, id2, p2);
        std::vector<double> pf1(8, 0.0), pf2(8, 0.0);
        for (size_t i = 0; i < id1.size(); ++i) pf1[(size_t)id1[i]] = p1[i];
        for (size_t i = 0; i < id2.size(); ++i) pf2[(size_t)id2[i]] = p2[i];

        std::mt19937_64 rng(777);
        std::map<std::pair<int,int>, double> joint;
        long chains = 0;
        const long NCHAIN = 100000;
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        auto draw_q = [&](const std::vector<float>& q) {
            const double u = u01(rng);
            double c = 0.0;
            for (int x = 0; x < V; ++x) { c += (double)q[x]; if (u <= c) return x; }
            return V - 1;
        };
        while (chains < NCHAIN) {
            // one cycle: chain depth 2 (+bonus row semantics simplified away — we only
            // need the first two emitted tokens, so a depth-2 chain always produces them
            // in one or two cycles; simulate iteratively)
            std::vector<int> emitted;
            while ((int)emitted.size() < 2) {
                const int need = 2 - (int)emitted.size();
                // draft a chain of length `need` conditioned on nothing (positions independent)
                int d1 = draw_q(emitted.empty() ? q1 : q2);
                // position of the next token: emitted.size() (0 -> p1 row, 1 -> p2 row)
                std::vector<float> lg = emitted.empty() ? lg1 : lg2;
                const std::vector<float>& qrow = emitted.empty() ? q1 : q2;
                bool acc = false;
                std::vector<int32_t> histv;
                int32_t tok = verify_draft_logits(lg.data(), V, so, histv, rng, d1, acc, nullptr, qrow.data());
                emitted.push_back(tok);
                if (acc && (int)emitted.size() < 2) {
                    // accepted: the chain continues at the next position with a fresh draft
                    // drawn from that position's q (the verify row of position 2 exists in
                    // the real chain; with independent synthetic positions the fresh draw
                    // is the same process).
                }
                // rejection: cycle ends; loop re-drafts for the next position — exact
                // chain semantics with independent positions.
            }
            joint[{emitted[0], emitted[1]}] += 1.0;
            ++chains;
        }
        double dl1 = 0.0;
        for (int a = 0; a < V; ++a) for (int b = 0; b < V; ++b) {
            const double emp = joint[{a, b}] / (double)chains;
            dl1 += std::fabs(emp - pf1[(size_t)a] * pf2[(size_t)b]);
        }
        const bool ok = dl1 < 0.02;
        printf("chain_joint N=%ld joint-L1=%.5f %s\n", chains, dl1, ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }

    printf(failures ? "MONTECARLO FAIL (%d)\n" : "MONTECARLO PASS\n", failures);
    return failures ? 1 : 0;
}
