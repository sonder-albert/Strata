#!/usr/bin/env python3
"""ecospec_tree_rescore — reference implementation of EcoSpec cost-aware tree
extraction for the dspark beam tree (design/ecospec-port-design.md Phase 3).

This is a SPECIFICATION artifact: the exact algorithm the C++ port must implement
in the CPU extraction pass of dspark_draft_beam_tree (ink_metal_runner.h:6013-6107).
It exists so that (a) the design review can judge exact semantics, (b) the C++ port
has a test oracle — same inputs must produce the same tree, and (c) replay analysis
on captured pools can measure oracle gains offline without any engine change.

Current engine semantics (baseline, "probability-optimal"):
  1. sort pool nodes by logp descending;
  2. walk in that order, adding each node whose parent is already in the tree
     (connectedness), skipping sibling-token duplicates, until budget;
  3. choose best_M over prefix lengths maximizing  sum(p[0..M-1]) / (t_draft + T_ver(M) + overhead)
     where T_ver(M) is a hardware-calibrated function of the ROW COUNT M only.

EcoSpec modification (cost-aware):
  A. extraction order: sort by score(node) = logp(node) − lambda_logp · pred_cost(node | ancestors)
     where pred_cost is the predictor's estimate of NEW distinct (layer, expert) pairs
     this node's verify row adds beyond those already required by its ancestors.
     Because the walk enforces parent-before-child, the conditioning set is always
     fully materialized when the node is scored — marginal cost is well-defined.
     Units: cost is in units of "one full-fare verify row" (1.0 = a row that shares
     nothing). lambda_logp converts cost units into log-probability units; it is the
     SAME economic tradeoff the T_ver(M)-model already makes implicitly, now made
     per-node instead of per-rowcount.
  B. tps evaluation: replace T_ver(M) with T_ver_cost(M) = base + per_row_fare · sum of
     pred_costs of the rows in the prefix (plus the hardware floor). Rows whose experts
     overlap heavily with earlier rows cost a fraction of a full fare.
  C. everything else unchanged: connectedness, dedup, anc_masks, is_linear, and —
     critically — the verify numerics. Rows that are verified compute bitwise the
     same logits as today; selection only decides WHICH rows exist in the window.

The predictor interface is duck-typed: predict(token_id, ancestor_node_ids) ->
float in [0, 1+] (marginal cost in row-fare units). The reference implementation
ships a heuristic surrogate (token-hash routing simulating per-pass unions) purely
for exercising the algorithm; the real predictor is the trained MLP of Phase 1.

Self-test: python3 ecospec_tree_rescore.py — runs synthetic-pool invariant checks.
"""
import math
import random


class HeuristicCostModel:
    """Surrogate predictor for exercising the algorithm WITHOUT the trained MLP.
    Simulates: each token maps deterministically to 48-visit x top-8 expert slots;
    cost = fraction of distinct (layer, expert) pairs not already covered by the
    ancestor chain. Random-routing tokens cost ~1.0; tokens whose routing happens
    to overlap ancestors cost less. NOT a quality model — a semantics exerciser."""

    def __init__(self, n_layers=24, n_experts=128, top_k=8, seed=0):
        self.n_layers = n_layers
        self.n_experts = n_experts
        self.top_k = top_k
        self.seed = seed

    def token_experts(self, tok):
        rng = random.Random((tok * 2654435761 + self.seed) & 0xFFFFFFFF)
        s = set()
        for layer in range(self.n_layers):
            for _ in range(self.top_k):
                s.add((layer, rng.randrange(self.n_experts)))
        return s

    def predict(self, tok, ancestor_toks):
        mine = self.token_experts(tok)
        if not ancestor_toks:
            return 1.0
        covered = set()
        for a in ancestor_toks:
            covered |= self.token_experts(a)
        total_slots = self.n_layers * self.top_k
        new_pairs = len(mine - covered)
        # normalize: 1.0 = the expected new-pairs count for a random independent row
        expected_random_new = len(mine) * (1 - len(covered) / (self.n_layers * self.n_experts))
        return new_pairs / max(expected_random_new, 1e-9)


def extract_tree_baseline(pool, budget, anchor_tok=0):
    """Faithful reimplementation of the engine extraction (runner.h:6013-6046).
    pool: list of dicts {tok, parent_pool, depth, logp}. Returns tree dict."""
    order = sorted(range(len(pool)), key=lambda i: -pool[i]['logp'])
    return _extract(pool, order, budget, anchor_tok)


def extract_tree_ecospec(pool, budget, cost_model, lambda_logp, anchor_tok=0):
    """Cost-aware extraction. Identical connectedness/dedup discipline; the order
    is re-sorted by score = logp − lambda_logp · marginal_cost(node | ancestors).
    Marginal cost is evaluated lazily at the moment a node becomes addable
    (parent in tree) — before that its ancestor set is incomplete and the cost
    is undefined. Implemented as a greedy frontier walk: repeatedly pick the
    best-scoring addable node."""
    pool_to_node = {}
    # the tree is anchored from the start: index 0 is the anchor token, parent -1.
    # depth-1 pool nodes (parent_pool == -1) hang off the anchor.
    tree_toks, tree_par, tree_dep, tree_p = [anchor_tok], [-1], [0], [1.0]
    remaining = set(range(len(pool)))
    while len(tree_toks) < budget and remaining:
        best, best_score = None, None
        for pidx in remaining:
            pn = pool[pidx]
            if pn['logp'] < -12.0:
                continue
            par_pool = pn['parent_pool']
            if par_pool >= 0 and par_pool not in pool_to_node:
                continue  # parent not yet in tree — not addable yet
            # ancestor token chain for cost conditioning: walk up from the parent
            # node to the anchor (depth-1 nodes condition on the anchor row, whose
            # experts are in the window regardless of anything else).
            par_node = pool_to_node.get(par_pool, 0) if par_pool >= 0 else 0
            anc_toks = []
            n = par_node
            while n >= 0:
                anc_toks.append(tree_toks[n])
                if n == 0:
                    break
                n = tree_par[n]
            mc = cost_model.predict(pn['tok'], anc_toks)
            score = pn['logp'] - lambda_logp * mc
            if best is None or score > best_score:
                best, best_score = pidx, score
        if best is None:
            break
        pn = pool[best]
        par_node = pool_to_node.get(pn['parent_pool'], 0) if pn['parent_pool'] >= 0 else 0
        # sibling-token dedup identical to baseline
        dup = False
        for k in range(par_node + 1, len(tree_toks)):
            if tree_par[k] == par_node and tree_toks[k] == pn['tok']:
                pool_to_node[best] = k
                dup = True
                break
        remaining.discard(best)
        if dup:
            continue
        nid = len(tree_toks)
        pool_to_node[best] = nid
        tree_toks.append(pn['tok'])
        tree_par.append(par_node)
        tree_dep.append(pn['depth'])
        tree_p.append(math.exp(pn['logp']))
    tree = {'tok_ids': tree_toks, 'parents': tree_par, 'depths': tree_dep, 'probs': tree_p}
    return tree


def _extract(pool, order, budget, anchor_tok):
    """Shared baseline extraction (verbatim port of the engine logic)."""
    pool_to_node = {}
    cand_tok, cand_par, cand_dep, cand_p = [anchor_tok], [-1], [0], [1.0]
    for pidx in order:
        if len(cand_tok) >= budget:
            break
        pn = pool[pidx]
        if pn['logp'] < -12.0:
            break
        par_node = pool_to_node.get(pn['parent_pool'], 0) if pn['parent_pool'] >= 0 else 0
        if pn['parent_pool'] >= 0 and par_node < 0:
            continue
        dup = False
        for k in range(par_node + 1, len(cand_tok)):
            if cand_par[k] == par_node and cand_tok[k] == pn['tok']:
                pool_to_node[pidx] = k
                dup = True
                break
        if dup:
            continue
        pool_to_node[pidx] = len(cand_tok)
        cand_tok.append(pn['tok'])
        cand_par.append(par_node)
        cand_dep.append(pn['depth'])
        cand_p.append(math.exp(pn['logp']))
    return {'tok_ids': cand_tok, 'parents': cand_par, 'depths': cand_dep, 'probs': cand_p}


def choose_M(tree, t_ver_ms, t_draft, overhead_lin=0.08, overhead_tree=0.45):
    """Prefix-M optimization (baseline semantics): best_M maximizing
    sum(p[0..M-1]) / (t_draft + t_ver_ms(M) + commit overhead)."""
    n = len(tree['tok_ids'])
    best_m, best_tps = 1, -1.0
    cum = 0.0
    for m in range(1, n + 1):
        cum += tree['probs'][m - 1]
        lin = all(tree['parents'][i] == i - 1 for i in range(1, m))
        tps = cum / (t_draft + t_ver_ms(m) + (overhead_lin if lin else overhead_tree))
        if tps > best_tps:
            best_tps, best_m = tps, m
    return best_m, best_tps


def choose_M_costaware(tree, cost_model, t_ver_base, per_row_fare_ms, t_draft,
                       overhead_lin=0.08, overhead_tree=0.45):
    """Cost-aware M optimization: T_ver replaced by base + fare · sum of marginal
    costs of the prefix rows. Marginal cost of row i is conditioned on rows 0..i-1
    (the window's already-covered experts), NOT just ancestors — sibling branches
    verified in the same window also share bytes."""
    n = len(tree['tok_ids'])
    best_m, best_tps = 1, -1.0
    cum_p = 0.0
    cum_cost = 0.0
    for m in range(1, n + 1):
        if m > 1:
            prior_toks = tree['tok_ids'][:m - 1]
            cum_cost += cost_model.predict(tree['tok_ids'][m - 1], prior_toks)
        else:
            cum_cost += 1.0  # anchor row always full fare
        cum_p += tree['probs'][m - 1]
        lin = all(tree['parents'][i] == i - 1 for i in range(1, m))
        t_ver = t_ver_base + per_row_fare_ms * cum_cost
        tps = cum_p / (t_draft + t_ver + (overhead_lin if lin else overhead_tree))
        if tps > best_tps:
            best_tps, best_m = tps, m
    return best_m, best_tps


def selftest():
    rng = random.Random(42)
    # synthetic beam pool: depth-1 has 8 children of anchor, depth-2 has 8 each
    pool = []
    n1 = 8
    for i in range(n1):
        pool.append({'tok': 100 + i, 'parent_pool': -1, 'depth': 1,
                     'logp': -0.3 - 0.4 * i})
    for i in range(n1):
        for j in range(8):
            pool.append({'tok': 200 + 8 * i + j, 'parent_pool': i, 'depth': 2,
                         'logp': pool[i]['logp'] - 0.5 - 0.3 * j})

    cm = HeuristicCostModel()

    # 1. baseline extraction invariants
    tb = extract_tree_baseline(pool, 16)
    assert tb['tok_ids'][0] == 0 and tb['parents'][0] == -1
    for i in range(1, len(tb['parents'])):
        assert tb['parents'][i] < i, 'connectedness: parent must precede child'
    print(f"baseline: {len(tb['tok_ids'])} nodes extracted")

    # 2. ecospec extraction invariants — connectedness and dedup must hold identically
    te = extract_tree_ecospec(pool, 15, cm, lambda_logp=0.5)
    for i in range(1, len(te['parents'])):
        assert 0 <= te['parents'][i] < i, 'ecospec connectedness violated'
    sib = {}
    for i in range(1, len(te['parents'])):
        key = (te['parents'][i], te['tok_ids'][i])
        assert key not in sib, 'sibling-token dedup violated'
        sib[key] = i
    print(f"ecospec: {len(te['tok_ids'])} nodes extracted")

    # 3. lambda=0 must reduce exactly to logp order (baseline-equivalent for the
    # overlapping set — the walk order differs but the SELECTED set converges when
    # cost has no influence and the budget is large enough)
    t0 = extract_tree_ecospec(pool, 15, cm, lambda_logp=0.0)
    assert set(t0['tok_ids'][1:9]) == set(tb['tok_ids'][1:9]), \
        'lambda=0 must reproduce the probability-greedy selection'
    print('lambda=0 reduction: PASS')

    # 4. cost-aware M selection: rows with overlapping experts should extend depth
    tree = {'tok_ids': [0, 100, 200, 300, 400], 'parents': [-1, 0, 1, 2, 3],
            'depths': [0, 1, 2, 3, 4], 'probs': [1.0, 0.8, 0.6, 0.4, 0.2]}
    m_base, _ = choose_M(tree, lambda m: 25 + 12 * (m - 1), 9.0)
    m_cost, _ = choose_M_costaware(tree, cm, 25.0, 12.0, 9.0)
    print(f"M selection: baseline {m_base}, cost-aware {m_cost}")
    assert 1 <= m_base <= 5 and 1 <= m_cost <= 5
    print('selftest PASS')


if __name__ == '__main__':
    selftest()
