#!/usr/bin/env python3
"""ecospec_phase0_analysis — EcoSpec Phase-0 sizing analysis (ecospec-port-design.md).

Reuses the wave91 TKD1 captures (/tmp/ubar_topk.bin.nd{1,3,6}) — zero new GPU work.
Complements ubar_analysis.py, which measures overlap ACROSS ROWS WITHIN ONE VISIT
(the dedup question). This script measures the EcoSpec cost structure:

  A. cross-visit union WITHIN one row: distinct experts across all 48 visits of a
     single decode step, decomposed by loop pass (visits 6..41 are the 12 core
     layers x 3 passes; pass(v) = (v - 6) % 12 for the modulo core schedule).
     This is the true byte cost of one verify row: every distinct (phys-layer,
     expert) pair is a separate weight read.
  B. window byte curve: for n consecutive steps, distinct (layer, expert) pairs
     across the whole window / (n * per-row slots). The headroom for cost-aware
     selection is the gap between this curve and its floor.
  C. pass-alignment: for the same physical core layer across passes 1/2/3 of the
     same token, expert-set overlap. q33 measured random overlap training-free;
     this re-verifies on production decode traffic and quantifies what a
     DuoMI-style anneal (wave90 §3) would have to lift.
  D. oracle headroom estimate: greedy-knockout upper bound — if selection could
     always pick the candidate whose experts are already in-window, the marginal
     bytes of steps 2..n collapse to the overlap floor. We report the ratio
     union_bytes(n) / worst_case_bytes(n) = median row-union curve, which IS the
     oracle saving ceiling under perfect prediction (bytes scale linearly in
     distinct experts under the verrow-cost model of wave91).

Anti-vacuity: >= 2000 decode steps required across captures, else INCONCLUSIVE.
Output: /tmp/ecospec_phase0_report.json + stdout verdict line.
"""
import json, os, struct, sys

CORE_START, CORE_END = 6, 18  # ink_metal_common.h: physical trunk/core/tail split
NCORE = CORE_END - CORE_START  # 12 core layers


def load_topk(path):
    """Handles both TKD1 (v1, fixed-size records, M==1) and TKD2 (v2, 2026-12-13,
    hdr[7]=M rows per step; per-visit row m contiguous at visit_base + m*top_k).
    Analysis uses row 0 (the decode row); verify rows belong to the phase1 join
    pipeline. Row-0 extraction keeps window_union/row_union semantics unchanged
    across format versions."""
    meta_path = path + '.meta.json'
    if not os.path.exists(path) or not os.path.exists(meta_path):
        return None, None
    meta = json.load(open(meta_path))
    n_visits = meta.get('n_visits', 48)
    top_k = meta.get('top_k', 8)
    data = open(path, 'rb').read()
    steps = []
    fmt = meta.get('format', 1)
    if fmt == 1:
        rec = 32 + n_visits * top_k * 4
        nsteps = len(data) // rec
        for i in range(nsteps):
            hdr = struct.unpack('<8i', data[i * rec:i * rec + 32])
            if hdr[0] != 0x544B4431:
                break
            arr = struct.unpack(f'<{n_visits * top_k}i', data[i * rec + 32:(i + 1) * rec])
            steps.append(arr)
    else:
        # TKD2/TKD3: variable-size records, walk the stream. v3 inserts M int32
        # pos deltas between header and expert rows (consumed here for framing,
        # row semantics unchanged — row0 analysis path unaffected).
        off = 0
        while off + 32 <= len(data):
            hdr = struct.unpack('<8i', data[off:off + 32])
            if hdr[0] not in (0x544B4432, 0x544B4433):
                break  # misaligned — stop rather than parse garbage
            M = hdr[7]
            if M < 1 or M > 16:
                break
            body = off + 32
            if hdr[0] == 0x544B4433:
                body += M * 4  # pos deltas (v3): framing only in this loader
            need = n_visits * M * top_k * 4
            if body + need > len(data):
                break  # truncated tail record
            row0 = []
            for v in range(n_visits):
                vb = body + v * M * top_k * 4
                row0.extend(struct.unpack(f'<{top_k}i', data[vb:vb + top_k * 4]))
            steps.append(row0)
            off = body + need
    return steps, (n_visits, top_k)


def phys_layer(visit):
    """Modulo core schedule (ink_metal_common.h:175-177): visits below core_start
    and at/after the tail map to themselves; core visits cycle layers 6..17.
    Pass of a core visit = (visit - core_start) // NCORE."""
    if visit < CORE_START:
        return visit, -1  # trunk, pass-less
    core_visits = 3 * NCORE  # fixed-3-pass production config
    if visit < CORE_START + core_visits:
        off = visit - CORE_START
        return CORE_START + (off % NCORE), off // NCORE
    return visit - 2 * NCORE, -1  # tail layers shift back after unrolling


def row_union(steps, shape):
    """Per-step distinct (phys_layer, expert) pairs, total and per-pass."""
    n_visits, top_k = shape
    totals, per_pass = [], {0: [], 1: [], 2: []}
    trunk_tail = []
    for arr in steps:
        seen = {}
        for v in range(n_visits):
            pl, ps = phys_layer(v)
            base = v * top_k
            for e in arr[base:base + top_k]:
                if e < 0:
                    continue
                seen.setdefault((pl, ps), set()).add(e)
        all_pairs = set()
        pp_counts = {0: set(), 1: set(), 2: set()}
        tt = set()
        for (pl, ps), es in seen.items():
            for e in es:
                all_pairs.add((pl, e))
                if ps >= 0:
                    pp_counts[ps].add((pl, e))
                else:
                    tt.add((pl, e))
        totals.append(len(all_pairs))
        for p in (0, 1, 2):
            per_pass[p].append(len(pp_counts[p]))
        trunk_tail.append(len(tt))
    return totals, per_pass, trunk_tail


def window_union(steps, shape, windows=(1, 2, 3, 4, 6, 8)):
    """distinct (phys, expert) pairs over n consecutive steps, normalized by
    n * (slots per row). Lower = more reuse absorbed for free by the window."""
    n_visits, top_k = shape
    slots_per_row = n_visits * top_k
    out = {}
    for n in windows:
        ratios, abss = [], []
        for i in range(len(steps) - n + 1):
            pairs = set()
            for j in range(n):
                arr = steps[i + j]
                for v in range(n_visits):
                    pl, _ps = phys_layer(v)
                    base = v * top_k
                    for e in arr[base:base + top_k]:
                        if e >= 0:
                            pairs.add((pl, e))
            abss.append(len(pairs))
            ratios.append(len(pairs) / (n * slots_per_row))
        if ratios:
            ratios.sort()
            out[n] = {'median_ratio': ratios[len(ratios) // 2],
                      'mean_ratio': sum(ratios) / len(ratios),
                      'median_abs': sorted(abss)[len(abss) // 2],
                      'n_samples': len(ratios)}
    return out


def pass_alignment(steps, shape):
    """Same physical core layer, same token, pass-pair Jaccard of expert sets.
    q33 prior: overlap ~= random (8/128 baseline ~= 0.06 mean Jaccard for two
    random 8-subsets). Lifting this is the DuoMI-anneal target."""
    n_visits, top_k = shape
    jacc = {(0, 1): [], (0, 2): [], (1, 2): []}
    rand_floor = []
    for arr in steps:
        for layer in range(NCORE):
            sets = []
            ok = True
            for p in range(3):
                v = CORE_START + p * NCORE + layer
                if v >= n_visits:
                    ok = False
                    break
                base = v * top_k
                sets.append(set(e for e in arr[base:base + top_k] if e >= 0))
            if not ok or any(not s for s in sets):
                continue
            for (a, b) in jacc:
                u = sets[a] | sets[b]
                if u:
                    jacc[(a, b)].append(len(sets[a] & sets[b]) / len(u))
    out = {}
    for k, v in jacc.items():
        if v:
            out[f'pass{k[0] + 1}v{k[1] + 1}'] = {'mean': sum(v) / len(v), 'n': len(v)}
    out['random_floor_note'] = 'two random 8-subsets of 128: E[Jaccard] ~= 0.062'
    return out


def main():
    all_steps = []
    shape = None
    per_nd = {}
    for nd in (1, 3, 6):
        steps, sh = load_topk(f'/tmp/ubar_topk.bin.nd{nd}')
        if steps:
            per_nd[nd] = len(steps)
            all_steps.extend(steps)
            shape = shape or sh
    report = {'steps_per_nd': per_nd, 'total_steps': len(all_steps)}
    print(f'steps captured: {per_nd} total={len(all_steps)}')
    if len(all_steps) < 2000 or shape is None:
        print('INCONCLUSIVE: < 2000 decode steps — rerun after 93-ubar-capture lands')
        report['verdict'] = 'INCONCLUSIVE'
        json.dump(report, open('/tmp/ecospec_phase0_report.json', 'w'), indent=1)
        return

    totals, per_pass, tt = row_union(all_steps, shape)
    totals.sort()
    report['row_union'] = {
        'median_distinct_pairs': totals[len(totals) // 2],
        'mean_distinct_pairs': sum(totals) / len(totals),
        'per_pass_mean': {str(p): sum(v) / len(v) for p, v in per_pass.items()},
        'trunk_tail_mean': sum(tt) / len(tt),
        'slots_per_row': shape[0] * shape[1],
    }
    print(f"row union: median {report['row_union']['median_distinct_pairs']} distinct "
          f"(layer,expert) pairs / {shape[0] * shape[1]} slots; "
          f"per-pass means {report['row_union']['per_pass_mean']}")

    wu = window_union(all_steps, shape)
    report['window_union'] = {str(n): wu[n] for n in wu}
    print('window byte curve (distinct pairs / worst-case slots):')
    for n in sorted(wu):
        print(f"  n={n}: ratio {wu[n]['median_ratio']:.3f} "
              f"(median {wu[n]['median_abs']} distinct pairs)")

    pa = pass_alignment(all_steps, shape)
    report['pass_alignment'] = pa
    for k in sorted(k for k in pa if k.startswith('pass')):
        print(f"  {k}: mean Jaccard {pa[k]['mean']:.3f} (random floor ~0.062)")

    # Oracle ceiling: bytes(1 row) is fixed; the saving potential of cost-aware
    # selection for a window of n rows is 1 - ratio(n)/ratio(1) relative to the
    # worst case where every row pays full fare. Interpretation: at the production
    # window (n=4 typical), if ratio(4)/ratio(1) = 0.6 then 40% of worst-case
    # bytes are already absorbed by natural reuse and the oracle headroom for
    # SELECTION is bounded by pushing ratio(n) toward its floor (the n=1 level
    # stretched over n rows). Report both numbers and let the reader judge.
    if 1 in wu and 4 in wu:
        r1, r4 = wu[1]['median_ratio'], wu[4]['median_ratio']
        natural_absorption = 1 - r4 / r1
        report['oracle'] = {
            'ratio_n1': r1, 'ratio_n4': r4,
            'natural_absorption_at_n4': natural_absorption,
            'note': 'natural absorption is FREE (hardware/window); EcoSpec oracle '
                    'headroom = pushing ratio_n4 further down toward the per-row '
                    'floor. <10% total-addressable -> downgrade; >=20% -> full speed.',
        }
        print(f"oracle: natural absorption at n=4 = {natural_absorption:.1%}; "
              f"ratio(1)={r1:.3f} ratio(4)={r4:.3f}")
        # addressable headroom: distinct pairs at n=4 vs the floor if reuse were perfect
        # floor estimate: pairs grow sublinearly; use ratio slope between n=1..8
        if 8 in wu:
            report['oracle']['ratio_n8'] = wu[8]['median_ratio']
        # verdict gate per design doc
        headroom_proxy = r1 - r4  # how much slack exists within a row's own union
        report['oracle']['headroom_proxy'] = headroom_proxy
        report['verdict'] = ('FULL-SPEED' if headroom_proxy >= 0.20 else
                             'DOWNGRADE' if headroom_proxy < 0.10 else 'MODERATE')
        print(f"verdict: {report['verdict']} (headroom_proxy {headroom_proxy:.3f})")
    else:
        report['verdict'] = 'INCONCLUSIVE'

    json.dump(report, open('/tmp/ecospec_phase0_report.json', 'w'), indent=1)
    print('wrote /tmp/ecospec_phase0_report.json')


if __name__ == '__main__':
    main()
