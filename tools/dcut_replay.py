#!/usr/bin/env python3
"""dcut_replay.py — offline replay of the online D-cut verify-depth controller.

Pre-registered gate (dcut-port-spec.md section 5): replaying the D-cut depth
sequence on verrow data with the REAL cost table + the margin->confidence sigmoid
map must show a cost-benefit improvement of >= 10% over fixed depth before the
engine A/B leg.

This script mirrors ink_serve.h's DCutState exactly (verify_ms EMA alpha=0.25 with
the bilateral 0.15ms monotone clamp, first-measurement extrapolation via
default_verify_ratios, gamma calibration gamma <- gamma*exp(0.08*err) clamped to
[0.25,4] on rejection windows only, r* = argmax U(r)/(t_draft+verify_ms[r]),
c_k = sigmoid((margin-13)/8.5), INK_SPEC_DCUT_CONST leg, auto-disable streak of 3).

Data: INK_VERROW_DUMP JSONL. Chain rows carry trunk margins (top1v-top2v) which the
replay uses as the DRAFT-margin proxy — the canonical-evidence caveat applies: the
proxy measured 0.79 pairwise discrimination on trunk margins; production uses true
draft margins which are expected strictly stronger.

Cost tables: vf witness lines in the same dump are merged-verify forwards (rows=8..10
in the q53 capture, i.e. BATCHED depth — extrapolating the linear fit to solo-chain
depths 1-2 produces negative cost and is not physically meaningful). This is the
biggest open measurement gap; the script therefore runs a cost-model matrix:
  fit        — least-squares ms=a+b*(rows+pf), monotone-clamped, floored at 0.5ms
  ratio      — measured depth anchor extrapolated through default_verify_ratios,
               the same curve the production engine bootstraps from
  flat<N>    — flat N ms per verify pass regardless of depth (weight-streaming
               dominance: marginal rows nearly free)
  linear<N>  — N ms per verified row (row-dominated cost stress bound)
plus the engine-faithful EMA bootstrap on top of whichever model is selected.

Usage:
  python3 dcut_replay.py verrow.jsonl [--cost-model ratio] [--t-draft 8.0]
          [--synth]

--synth runs the built-in synthetic self-test suite instead of real data.
"""
import argparse
import json
import math
import random
import sys
from collections import defaultdict, Counter

# nanoattention default_verify_ratios (dcut-port-spec.md, Zeno-anchored)
RATIOS = [0.598, 0.710, 0.780, 0.838, 0.887, 0.941, 0.974, 1.000]
# engine offline per-position means (ink_serve.h dcut_const_confs, tail 0.75)
CONST_CONFS = [0.624, 0.585, 0.655, 0.681, 0.75, 0.75, 0.75, 0.75]
MU, S = 13.0, 8.5  # offline sigmoid fit (canonical-evidence.md, calib err 0.0001)


def c_from_margin(margin):
    return 1.0 / (1.0 + math.exp(-(margin - MU) / S))


def clamp_c(c):
    return min(1.0, max(1e-6, c))


class DCutState:
    """Line-for-line port of ink_serve.h::DCutState (same clamps, same order)."""

    def __init__(self):
        self.initialized = False
        self.draft_ms = 3.9
        self.verify_ms = [30.4 * r for r in RATIOS]
        self.gamma = 1.0
        self.cycles = 0
        self.slow_streak = 0
        self.disabled = False

    def select(self, confs, max_len):
        if max_len <= 1:
            return max_len
        surv = [0.0] * 8
        util = [0.0] * 8
        surv[0] = 1.0
        util[0] = 1.0
        for k in range(1, max_len):
            c = clamp_c(confs[k - 1]) if k - 1 < len(confs) else 1e-6
            surv[k] = surv[k - 1] * c ** self.gamma
            util[k] = util[k - 1] + surv[k]
        best_r, best_tp = max_len, -1.0
        for r in range(1, max_len + 1):
            idx = r - 1
            cost = max(1e-3, self.draft_ms + self.verify_ms[idx])
            tp = util[idx] / cost
            if tp > best_tp:
                best_tp, best_r = tp, r
        return best_r

    def fixed_tp(self, confs, max_len):
        if max_len < 1:
            return 0.0
        surv, util = 1.0, 1.0
        for k in range(1, max_len):
            c = clamp_c(confs[k - 1]) if k - 1 < len(confs) else 1e-6
            surv *= c ** self.gamma
            util += surv
        return util / max(1e-3, self.draft_ms + self.verify_ms[max_len - 1])

    def observe(self, draft_ms_obs, verify_r, verify_ms_obs, confs, acc, max_len):
        if verify_r < 1 or verify_r > 8:
            return
        r_idx = verify_r - 1
        if not self.initialized:
            self.initialized = True
            if 0.1 < draft_ms_obs < 1000.0:
                self.draft_ms = draft_ms_obs
            r_ref = RATIOS[r_idx]
            if 0.5 < verify_ms_obs < 5000.0:
                for j in range(min(max_len, 8)):
                    self.verify_ms[j] = max(0.5, verify_ms_obs * (RATIOS[j] / r_ref))
        else:
            alpha = 0.25
            if 0.1 < draft_ms_obs < 1000.0:
                self.draft_ms = (1.0 - alpha) * self.draft_ms + alpha * draft_ms_obs
            if 0.5 < verify_ms_obs < 5000.0:
                self.verify_ms[r_idx] = (1.0 - alpha) * self.verify_ms[r_idx] + alpha * verify_ms_obs
                for j in range(r_idx + 1, 8):
                    if self.verify_ms[j] < self.verify_ms[j - 1] + 0.15:
                        self.verify_ms[j] = self.verify_ms[j - 1] + 0.15
                for j in range(r_idx, 0, -1):
                    if self.verify_ms[j - 1] > self.verify_ms[j] - 0.15:
                        self.verify_ms[j - 1] = max(0.5, self.verify_ms[j] - 0.15)
        # gamma calibration only on windows ending in a rejection inside the chain
        if verify_r > 1 and acc + 1 <= verify_r:
            s, pred = 1.0, 0.0
            for k in range(min(verify_r - 1, len(confs))):
                c = clamp_c(confs[k])
                s *= c ** self.gamma
                pred += s
            err = min(1.0, max(-1.0, (pred - acc) / float(verify_r - 1)))
            self.gamma = min(4.0, max(0.25, self.gamma * math.exp(0.08 * err)))


def fit_cost_table(vf_pts, max_depth=7):
    """Least squares ms = a + b*(rows+pf); verify_ms[r] = a + b*(r+1)."""
    xs = [p[0] for p in vf_pts]
    ys = [p[1] for p in vf_pts]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in vf_pts)
    var = sum((x - mx) ** 2 for x in xs)
    b = cov / var if var > 0 else 0.0
    a = my - b * mx
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in vf_pts)
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    costs = [max(0.5, a + b * (r + 1)) for r in range(1, max_depth + 1)]
    for i in range(1, len(costs)):
        costs[i] = max(costs[i], costs[i - 1] + 0.15)
    return costs, dict(a=a, b=b, r2=r2, n=n)


def ratio_cost_table(anchor_ms, max_depth=7):
    return [max(0.5, anchor_ms * RATIOS[r - 1]) for r in range(1, max_depth + 1)]


def cost_table(model, vf_pts, max_depth=7):
    if model.startswith('csv:'):
        # measured table straight from dcut_costscan.py's verify_ms_by_depth —
        # the pre-registered gate leg once the solo-chain scan lands.
        vals = [float(x) for x in model[4:].split(',') if x.strip()]
        if len(vals) < max_depth:
            vals += [vals[-1]] * (max_depth - len(vals))
        return vals[:max_depth]
    if model == 'scan':
        # load a dcut_costscan output JSON and use its median verify_ms_by_depth
        import os
        scan_path = os.environ.get('DCUT_SCAN_JSON', '/tmp/dcut_costscan_logits.json')
        with open(scan_path) as f:
            scan = json.load(f)
        vals = [v if v is not None else 0.0 for v in scan['verify_ms_by_depth']]
        if len(vals) < max_depth:
            vals += [vals[-1]] * (max_depth - len(vals))
        return vals[:max_depth]
    if model == 'fit':
        return fit_cost_table(vf_pts, max_depth)[0]
    if model == 'ratio':
        # anchor: median ms of the densest vf row population, mapped to depth rows-1,
        # rescaled so the table reproduces the anchor at its own depth exactly.
        by_rows = defaultdict(list)
        for x, y in vf_pts:
            by_rows[x].append(y)
        if by_rows:
            rows, vals = max(by_rows.items(), key=lambda kv: len(kv[1]))
            anchor = sorted(vals)[len(vals) // 2]
        else:
            rows, anchor = 8, 134.0
        depth = min(max(rows - 1, 1), max_depth)
        base = ratio_cost_table(anchor, max_depth)
        scale = anchor / max(1e-9, base[depth - 1])
        return [c * scale for c in base]
    if model.startswith('flat'):
        v = float(model[4:] or 100.0)
        return [v] * max_depth
    if model.startswith('linear'):
        v = float(model[6:] or 15.0)
        return [v * r for r in range(1, max_depth + 1)]
    raise ValueError('unknown cost model: ' + model)


def load_chains(path):
    rows, vfs = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get('vf') == 1:
                vfs.append(d)
            elif 'i' in d and 'ok' in d:
                rows.append(d)
    chains = defaultdict(list)
    for r in rows:
        chains[(r['slot'], r['pos'] - r['i'])].append(r)
    out = []
    for key in sorted(chains):
        rs = sorted(chains[key], key=lambda r: r['i'])
        drafts = [r for r in rs if r.get('draft', -1) != -1]
        if not drafts:
            continue
        ok = [bool(r['ok']) for r in drafts]
        margins = [float(r['top1v']) - float(r['top2v']) for r in drafts]
        out.append(dict(ok=ok, margins=margins, key=key))
    vf_pts = [(v['rows'] + v.get('pf', 0), v['ms']) for v in vfs]
    return out, vf_pts


def replay(chains, base_costs, t_draft, conf_mode='margin', gamma0=1.0, max_len=7):
    """Replay the online controller over recorded chains.

    Observed verify cost per cycle is the MODEL cost at the run depth (the replay
    has no wall clock); the EMA bootstrap therefore converges onto the model table,
    exactly the fixed point the production engine converges to in steady state.
    Depth decisions use the full drafted length (max_len); chains shorter than
    max_len in the data contribute 0-confidence positions beyond their end —
    which is also what censoring forces: deeper positions are unobservable."""
    st = DCutState()
    st.gamma = gamma0
    hist = Counter()
    tot_cost = 0.0
    tot_tok = 0
    rows_verified = 0
    disables = 0
    first_rej_waste = 0
    decisions = []  # (chain key, selected depth) per cycle, for group discrimination analysis
    for ch in chains:
        ok, margins = ch['ok'], ch['margins']
        nd_data = len(ok)
        first_rej = ok.index(False) if False in ok else None
        if conf_mode == 'margin':
            confs = [c_from_margin(margins[k]) if k < nd_data else 0.0
                     for k in range(max_len)]
        else:
            confs = list(CONST_CONFS[:max_len])
        # decision (mirror: max_len = nd drafted; clamp degenerate into [1, max_len])
        if st.disabled:
            sel = max_len
        else:
            sel = st.select(confs, max_len)
            sel = max(1, min(sel, max_len))
        run_depth = min(sel, nd_data)
        hist[sel] += 1
        decisions.append((ch['key'], sel))
        # outcome at run_depth: first rejection ends the window; tokens = accepted
        # drafts + the correction/bonus token + the anchor token.
        if first_rej is not None and first_rej < run_depth:
            acc_drafts = first_rej
            tokens = first_rej + 2
        else:
            acc_drafts = run_depth
            tokens = run_depth + 1
        vcost = base_costs[min(run_depth, len(base_costs)) - 1]
        tot_cost += t_draft + vcost
        tot_tok += tokens
        rows_verified += run_depth + 1
        if first_rej is not None:
            first_rej_waste += max(0, run_depth - first_rej)
        st.observe(t_draft, run_depth, vcost, confs, acc_drafts, max_len)
        st.cycles += 1
        realized = (t_draft + vcost) / max(1, tokens)
        cost_full = 1.0 / max(1e-9, st.fixed_tp(confs, max_len))
        if not st.disabled:
            if realized > cost_full:
                st.slow_streak += 1
                if st.slow_streak >= 3:
                    st.disabled = True
                    disables += 1
            else:
                st.slow_streak = 0
    eff = tot_tok / max(1e-9, tot_cost)
    return dict(eff=eff, tok=tot_tok, cost=tot_cost, hist=hist,
                gamma_final=st.gamma, cycles=st.cycles, disabled=st.disabled,
                disables=disables, rows_verified=rows_verified,
                waste_beyond_first_reject=first_rej_waste,
                decisions=decisions,
                verify_table=list(st.verify_ms))


def replay_fixed(chains, base_costs, t_draft, depth):
    tot_cost = 0.0
    tot_tok = 0
    hist = Counter()
    for ch in chains:
        ok = ch['ok']
        run_depth = min(depth, len(ok))
        hist[depth] += 1
        first_rej = ok.index(False) if False in ok else None
        if first_rej is not None and first_rej < run_depth:
            tokens = first_rej + 2
        else:
            tokens = run_depth + 1
        vcost = base_costs[min(run_depth, len(base_costs)) - 1]
        tot_cost += t_draft + vcost
        tot_tok += tokens
    return dict(eff=tot_tok / max(1e-9, tot_cost), tok=tot_tok, cost=tot_cost, hist=hist)


def synth_chains(kind, n=400, seed=7, depth=7):
    rng = random.Random(seed)
    chains = []
    for i in range(n):
        ok, margins = [], []
        if kind == 'oracle':
            # positions 0-1 almost surely accept, 2+ almost surely reject
            for k in range(depth):
                p = 0.95 if k < 2 else 0.05
                acc = rng.random() < p
                ok.append(acc)
                margins.append(rng.gauss(30, 4) if acc else rng.gauss(4, 3))
        elif kind == 'bimodal':
            easy = (i % 2 == 0)
            for k in range(depth):
                if easy:
                    p = 0.93
                else:
                    p = 0.25 if k < 2 else 0.05
                acc = rng.random() < p
                ok.append(acc)
                margins.append(rng.gauss(28, 4) if acc else rng.gauss(5, 3))
        elif kind == 'flat':
            for k in range(depth):
                acc = rng.random() < 0.6
                ok.append(acc)
                margins.append(rng.gauss(13, 8))
        else:
            raise ValueError(kind)
        chains.append(dict(ok=ok, margins=margins, key=('synth', i)))
    return chains


def report(name, res, fixed):
    imp = (res['eff'] / fixed['eff'] - 1.0) * 100.0
    lines = []
    lines.append(f"[{name}] dcut eff {res['eff']:.4f} tok/ms vs fixed {fixed['eff']:.4f} "
                 f"-> improvement {imp:+.1f}%  ({'PASS' if imp >= 10.0 else 'FAIL'} vs +10% gate)")
    lines.append(f"  depth histogram: {dict(sorted(res['hist'].items()))}  "
                 f"gamma final {res['gamma_final']:.2f}  disables {res['disables']}  "
                 f"rows verified {res['rows_verified']}")
    lines.append(f"  verify table final: {['%.1f' % v for v in res['verify_table']]}")
    return '\n'.join(lines), imp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('verrow', nargs='?', default=None)
    ap.add_argument('--cost-model', default='matrix',
                    help='fit | ratio | flat<N> | linear<N> | scan (dcut_costscan JSON '
                         'via DCUT_SCAN_JSON) | csv:v1,v2,... | matrix (run all)')
    ap.add_argument('--costs', default=None,
                    help='comma-separated measured verify_ms[1..7]; overrides --cost-model '
                         'with the measured table (dcut_costscan verify_ms_by_depth)')
    ap.add_argument('--t-draft', type=float, default=8.0)
    ap.add_argument('--max-len', type=int, default=7)
    ap.add_argument('--fixed-depth', type=int, default=7)
    ap.add_argument('--conf', default='both', choices=['margin', 'const', 'both'])
    ap.add_argument('--synth', action='store_true', help='run synthetic self-test suite')
    args = ap.parse_args()

    if args.synth:
        return synth_suite(args)

    if not args.verrow:
        print('error: verrow JSONL path required (or --synth)')
        return 2
    chains, vf_pts = load_chains(args.verrow)
    if not chains:
        print('no chains parsed')
        return 1
    print(f'chains: {len(chains)}, vf samples: {len(vf_pts)}')
    lens = Counter(len(c['ok']) for c in chains)
    print(f'chain length distribution: {dict(sorted(lens.items()))}')
    if len(vf_pts) >= 30:
        costs_f, fitinfo = fit_cost_table(vf_pts)
        print(f"vf fit: ms = {fitinfo['a']:.2f} + {fitinfo['b']:.2f}*rows "
              f"(R2={fitinfo['r2']:.3f}, n={fitinfo['n']})")
        print('  NOTE: vf rows are merged-verify BATCH depths (8-10 rows); the linear '
              'fit extrapolated to solo depths 1-2 is unphysical (negative intercept) '
              '— treat fit as a stress bound, ratio as the production-faithful curve.')
    else:
        print('INSUFFICIENT vf samples for fit; ratio model uses the default anchor')

    if args.costs:
        args.cost_model = 'csv:' + args.costs
    models = ['ratio', 'fit', 'flat100', 'linear15'] if args.cost_model == 'matrix' else [args.cost_model]
    confs = ['margin', 'const'] if args.conf == 'both' else [args.conf]
    overall = []
    for model in models:
        try:
            base = cost_table(model, vf_pts, args.max_len)
        except Exception as e:
            print(f'cost model {model}: {e}')
            continue
        print(f'\n== cost model {model}: verify_ms[r=1..{args.max_len}] = '
              + ','.join(f'{c:.1f}' for c in base))
        for cm in confs:
            fixed = replay_fixed(chains, base, args.t_draft, args.fixed_depth)
            res = replay(chains, base, args.t_draft, conf_mode=cm, max_len=args.max_len)
            txt, imp = report(f'{model}/{cm}', res, fixed)
            print(txt)
            overall.append((f'{model}/{cm}', imp))
    print('\n== verdict matrix (improvement vs fixed-%d) ==' % args.fixed_depth)
    for name, imp in overall:
        print(f'  {name:24s} {imp:+.1f}%  {"PASS" if imp >= 10.0 else "FAIL"}')
    n_pass = sum(1 for _, i in overall if i >= 10.0)
    print(f'\nGATE: {n_pass}/{len(overall)} legs pass the +10% pre-registered threshold.')
    return 0


def synth_suite(args):
    print('== synthetic self-test suite ==')
    fails = []
    base_flat = cost_table('flat100', [], args.max_len)
    base_lin = cost_table('linear15', [], args.max_len)

    # Cost-model note: under a FLAT verify cost table deep is always optimal
    # (extra rows are free, utility is non-decreasing in depth) — expecting
    # shallow depths there would be testing the wrong thing. Cases that test
    # depth discrimination therefore use linear15 (15ms/row marginal), and the
    # flat-cost case checks the inverse: the controller must run DEEP.
    base_ratio = ratio_cost_table(134.0, args.max_len)

    # (a) oracle: planted shallow optimum (positions 0-1 accept, 2+ reject),
    # row-dominated cost -> the planted optimum r*=2 must dominate the histogram.
    ch = synth_chains('oracle')
    res = replay(ch, base_lin, args.t_draft, max_len=args.max_len)
    modal_depth = res['hist'].most_common(1)[0][0]
    ok_a = modal_depth <= 3
    print(f"(a) oracle case (linear cost): modal depth {modal_depth} (expect <=3), "
          f"hist {dict(sorted(res['hist'].items()))} -> {'OK' if ok_a else 'FAIL'}")
    if not ok_a:
        fails.append('oracle')

    # (b) bimodal: easy chains deep / hard chains shallow, row-dominated cost.
    # Adaptive must split the histogram AND beat fixed-7 by a wide margin
    # (fixed-7 wastes 5+ rows on every hard chain).
    ch = synth_chains('bimodal')
    fixed = replay_fixed(ch, base_lin, args.t_draft, args.fixed_depth)
    res = replay(ch, base_lin, args.t_draft, max_len=args.max_len)
    imp = (res['eff'] / fixed['eff'] - 1) * 100
    # discrimination is the meaningful assertion: easy chains (even index) must
    # run deeper on average than hard chains (odd index) — a constant-depth
    # histogram is fine ONLY if the input truly carries no signal (case c).
    easy_d = [s for (k, s) in res['decisions'] if k[1] % 2 == 0]
    hard_d = [s for (k, s) in res['decisions'] if k[1] % 2 == 1]
    mean_easy = sum(easy_d) / max(1, len(easy_d))
    mean_hard = sum(hard_d) / max(1, len(hard_d))
    ok_b = imp > 10.0 and mean_easy > mean_hard
    print(f"(b) bimodal case (linear cost): improvement {imp:+.1f}% (expect >+10), "
          f"mean depth easy {mean_easy:.2f} > hard {mean_hard:.2f} (discrimination), "
          f"hist {dict(sorted(res['hist'].items()))} -> {'OK' if ok_b else 'FAIL'}")
    if not ok_b:
        fails.append('bimodal')

    # (c) flat margins carry no signal: no catastrophic loss vs fixed,
    # gamma stays inside the clamp, no auto-disable storm.
    ch = synth_chains('flat')
    fixed = replay_fixed(ch, base_ratio, args.t_draft, args.fixed_depth)
    res = replay(ch, base_ratio, args.t_draft, max_len=args.max_len)
    imp = (res['eff'] / fixed['eff'] - 1) * 100
    ok_c = imp > -15.0 and 0.25 <= res['gamma_final'] <= 4.0
    print(f"(c) flat-signal case (ratio cost): improvement {imp:+.1f}% (expect > -15), "
          f"gamma {res['gamma_final']:.2f} in [0.25,4] -> {'OK' if ok_c else 'FAIL'}")
    if not ok_c:
        fails.append('flat')

    # (d) cost-table sensitivity: same data, flat vs linear marginal cost.
    # The controller's depth must move monotonically with the cost curve:
    # flat-cost mean depth strictly greater than linear-cost mean depth.
    # (Absolute "must hit cap" is NOT correct: the engine bootstraps unobserved
    # depths through default_verify_ratios, so the learned table never goes truly
    # flat for unexplored depths — engine-faithful prior lock-in, see report.)
    ch = synth_chains('oracle')
    res_flat = replay(ch, base_flat, args.t_draft, max_len=args.max_len)
    res_lin = replay(ch, base_lin, args.t_draft, max_len=args.max_len)
    md_flat = sum(d * n for d, n in res_flat['hist'].items()) / max(1, sum(res_flat['hist'].values()))
    md_lin = sum(d * n for d, n in res_lin['hist'].items()) / max(1, sum(res_lin['hist'].values()))
    ok_d = md_flat > md_lin
    print(f"(d) cost sensitivity (oracle data): mean depth flat {md_flat:.2f} > "
          f"linear {md_lin:.2f} -> {'OK' if ok_d else 'FAIL'}")
    if not ok_d:
        fails.append('cost-sensitivity')

    if fails:
        print(f'\nSYNTH SUITE: FAIL ({len(fails)} cases: {", ".join(fails)})')
        return 1
    print('\nSYNTH SUITE: all cases pass — replay engine semantics sane.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
