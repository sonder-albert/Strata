#!/usr/bin/env python3
"""crosspass_offline_probes.py — offline (CPU-only) re-analysis of the existing
INK_ATTN_TAP dumps in ~/dageno-modelbench/research/crosspass-attn/.

Probe 1 (loop-axis KV singular spectrum): INFEASIBLE offline. The tap kernel
(ink_metal_ops.metal::ink_attn_tap_ref) writes ONLY normalized per-position
attention probabilities + sink mass. K is read for scoring but never copied
out, V is never read ("no V"). No K/V tensors exist anywhere in the artifact.
Probe 2 (pass-3-KV-for-pass-1-query substitution): INFEASIBLE offline. It needs
pass-1 query vectors applied to pass-2 KV; queries are never dumped either.
Both probes are documented in the report with the exact instrumentation gap
instead of fabricated numbers.
Probe 3 (index-overlap sharpening): COMPUTABLE, implemented here.

No GPU, no network, no model weights. Pure numpy on the 6 x 36MB bin files,
read one file at a time.

Usage:
  python3 crosspass_offline_probes.py [--out DIR] [--json PATH]
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np

OUT_DIR_DEFAULT = str(Path.home() / "dageno-modelbench/research/crosspass-attn")

K_TOP = 64
WARMUP_POS = 16
POS_BUCKETS = [(16, 96), (96, 192), (192, 292)]
PASS_PAIRS = ((0, 1), (1, 2), (0, 2))


def parse_dump(out):
    """Same record format as tools/crosspass_attn_measure.py::parse_dump.
    ~216MB total across 6 files; raw file bytes are dropped per file."""
    meta = json.loads((Path(out) / "attn_tap_meta.json").read_text())
    ring, nh = meta["ring"], meta["n_head"]
    visits = {}
    for t in meta["targets"]:
        visits[t["visit"]] = {"pass": t["pass"], "phys": t["phys_layer"],
                              "is_swa": t["is_swa"], "rows": {}}
    for vf in sorted(Path(out).glob("attn_tap_v*.bin")):
        v = int(vf.stem.split("_v")[1])
        data = vf.read_bytes()
        off = 0
        rows = visits[v]["rows"]
        while off < len(data):
            hdr = struct.unpack_from("<16i", data, off)
            off += 64
            magic, ver, vv, pass_idx, ip, is_swa, seq, M, nh_r, ring_r = hdr[:10]
            assert magic == 0x41545031, f"bad magic in {vf}"
            assert nh_r == nh and ring_r == ring
            pos = struct.unpack_from(f"<{M}i", data, off); off += 4 * M
            tok = struct.unpack_from(f"<{M}i", data, off); off += 4 * M
            rowlen = nh * ring
            probs = np.frombuffer(data, dtype="<f4", count=M * rowlen,
                                  offset=off).reshape(M, nh, ring)
            off += 4 * M * rowlen
            sinks = np.frombuffer(data, dtype="<f4", count=M * nh,
                                  offset=off).reshape(M, nh)
            off += 4 * M * nh
            for m in range(M):
                rows[pos[m]] = {"probs": probs[m].copy(),
                                "sink": sinks[m].copy(), "tok": tok[m]}
        del data
    return meta, visits


def wlen_of(qp, is_swa):
    return min(qp + 1, 1024) if is_swa else qp + 1


def recency_slots(qp, ring, k):
    return [(qp - j) % ring for j in range(k)]


def stats_rowhead(a, b, qp, ring, is_swa):
    """a,b: [ring] prob rows for pass_a/pass_b at the same query position qp."""
    wlen = wlen_of(qp, is_swa)
    if wlen < 2 * K_TOP:
        return None
    k = min(K_TOP, wlen)
    idx_a = np.argpartition(-a, k - 1)[:k]
    idx_b = np.argpartition(-b, k - 1)[:k]
    set_a, set_b = set(idx_a.tolist()), set(idx_b.tolist())
    jacc = len(set_a & set_b) / k
    mass_b_on_a = float(b[idx_a].sum())
    mass_a_on_b = float(a[idx_b].sum())
    rec = recency_slots(qp, ring, k)
    rec_set = set(rec)
    rec_b = float(b[rec].sum())
    base_pos = qp - wlen + 1
    jacc_a_vs_rec = len(set_a & rec_set) / k
    jacc_b_vs_rec = len(set_b & rec_set) / k
    # uniform structural baseline for cross-pass jaccard: k/wlen
    uni_jacc = k / wlen
    # forward-reuse survival: fraction of a's top-k positions still inside the
    # window of a query at qp+shift (SWA eviction is the index-reuse hazard).
    survival = {}
    for shift in (8, 32, 128):
        qp2 = qp + shift
        wlen2 = wlen_of(qp2, is_swa)
        lo2 = qp2 - wlen2 + 1
        cnt = 0
        for s in set_a:
            p = qp - ((qp - s) % ring)  # position held by slot s at time qp
            if p >= lo2:
                cnt += 1
        survival[str(shift)] = cnt / k
    # entropy + cosine over the shared window
    aw = np.zeros(wlen, dtype=np.float64)
    av = np.zeros(wlen, dtype=np.float64)
    for j in range(wlen):
        aw[j] = b[(base_pos + j) % ring]
        av[j] = a[(base_pos + j) % ring]
    tot = aw.sum()
    qb = aw / tot if tot > 0 else aw
    ent = float(-np.sum(qb[qb > 0] * np.log(qb[qb > 0]))) if tot > 0 else 0.0
    na, nb = np.linalg.norm(av), np.linalg.norm(aw)
    cos = float(av @ aw / (na * nb)) if na > 0 and nb > 0 else 0.0
    return {"jacc": jacc, "mass_b_on_a": mass_b_on_a, "mass_a_on_b": mass_a_on_b,
            "rec_b": rec_b, "uni_jacc": uni_jacc,
            "jacc_a_vs_rec": jacc_a_vs_rec, "jacc_b_vs_rec": jacc_b_vs_rec,
            "survival": survival, "entropy_b": ent, "cos": cos,
            "excess_mass": mass_b_on_a - rec_b}


def agg(rows):
    if not rows:
        return None
    out = {}
    for key in ("jacc", "mass_b_on_a", "mass_a_on_b", "rec_b", "uni_jacc",
                "jacc_a_vs_rec", "jacc_b_vs_rec", "entropy_b", "cos", "excess_mass"):
        v = np.array([r[key] for r in rows], dtype=np.float64)
        out[key] = {"mean": float(v.mean()), "p10": float(np.quantile(v, 0.1)),
                    "p50": float(np.quantile(v, 0.5)), "p90": float(np.quantile(v, 0.9))}
    sv = {}
    for sh in rows[0]["survival"]:
        v = np.array([r["survival"][sh] for r in rows])
        sv[sh] = float(v.mean())
    out["survival_mean"] = sv
    out["n"] = len(rows)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DIR_DEFAULT)
    ap.add_argument("--json", default=str(Path(OUT_DIR_DEFAULT).parent / "probe3_sharpened.json"))
    args = ap.parse_args()
    out = Path(args.out)
    meta, visits = parse_dump(out)
    ring, nh = meta["ring"], meta["n_head"]

    layers = {}
    for v, ent in visits.items():
        layers.setdefault(ent["phys"], {})[ent["pass"]] = ent

    result = {"ring": ring, "n_head": nh, "k_top": K_TOP, "layers": {}}
    for phys in sorted(layers):
        passes = layers[phys]
        if not all(p in passes and passes[p]["rows"] for p in (0, 1, 2)):
            continue
        is_swa = passes[0]["is_swa"]
        common = None
        for p in (0, 1, 2):
            s = {qp for qp in passes[p]["rows"] if qp >= WARMUP_POS}
            common = s if common is None else (common & s)
        qps = sorted(common)
        lay = {"is_swa": bool(is_swa), "n_positions": len(qps),
               "pairs": {}, "by_pos_bucket": {}, "by_head": {}, "per_pass": {}}

        for p in (0, 1, 2):
            ents, top1, sinks = [], [], []
            for qp in qps:
                row = passes[p]["rows"][qp]
                P = row["probs"]
                wlen = wlen_of(qp, is_swa)
                base = qp - wlen + 1
                for h in range(nh):
                    aw = np.array([P[h][(base + j) % ring] for j in range(wlen)], dtype=np.float64)
                    tot = aw.sum()
                    if tot <= 0:
                        continue
                    q = aw / tot
                    ents.append(float(-np.sum(q[q > 0] * np.log(q[q > 0]))))
                    top1.append(float(q.max()))
                    sinks.append(float(row["sink"][h]))
            mean_wlen = float(np.mean([wlen_of(qp, is_swa) for qp in qps]))
            lay["per_pass"][f"pass{p}"] = {
                "entropy_mean": float(np.mean(ents)),
                "entropy_over_logwlen": float(np.mean(ents) / np.log(mean_wlen)),
                "top1_mass_mean": float(np.mean(top1)),
                "sink_mass_mean": float(np.mean(sinks)),
            }

        for (pa, pb) in PASS_PAIRS:
            pair_name = f"p{pa}->p{pb}"
            all_rows = []
            bucket_rows = {f"{lo}-{hi}": [] for lo, hi in POS_BUCKETS}
            head_rows = {h: [] for h in range(nh)}
            for qp in qps:
                ra, rb = passes[pa]["rows"][qp], passes[pb]["rows"][qp]
                for h in range(nh):
                    st = stats_rowhead(ra["probs"][h], rb["probs"][h],
                                       qp, ring, is_swa)
                    if st is None:
                        continue
                    all_rows.append(st)
                    for lo, hi in POS_BUCKETS:
                        if lo <= qp < hi:
                            bucket_rows[f"{lo}-{hi}"].append(st)
                    head_rows[h].append(st)
            lay["pairs"][pair_name] = agg(all_rows)
            bb = {}
            for bname, rows in bucket_rows.items():
                bb[bname] = agg(rows)
            lay["by_pos_bucket"][pair_name] = bb
            hb = {}
            for h, rows in head_rows.items():
                a2 = agg(rows)
                if a2:
                    hb[str(h)] = {"excess_mass_mean": a2["excess_mass"]["mean"],
                                  "jacc_mean": a2["jacc"]["mean"],
                                  "cos_mean": a2["cos"]["mean"], "n": len(rows)}
            lay["by_head"][pair_name] = hb
        result["layers"][str(phys)] = lay

    Path(args.json).write_text(json.dumps(result, indent=1))
    print(f"[done] wrote {args.json}")
    for phys, lay in result["layers"].items():
        tag = "SWA" if lay["is_swa"] else "GLOBAL"
        print(f"\n== L{phys} ({tag}) ==")
        for pair, a in lay["pairs"].items():
            if not a:
                continue
            print(f"  {pair}: jacc={a['jacc']['mean']:.3f} (uniform {a['uni_jacc']['mean']:.3f}) "
                  f"mass_b_on_a={a['mass_b_on_a']['mean']:.3f} recency={a['rec_b']['mean']:.3f} "
                  f"excess={a['excess_mass']['mean']:+.3f} cos={a['cos']['mean']:.3f} "
                  f"surv+8/32/128={a['survival_mean']['8']:.2f}/{a['survival_mean']['32']:.2f}/{a['survival_mean']['128']:.2f}")
        for pair, bb in lay["by_pos_bucket"].items():
            line = f"  {pair} by-pos:"
            for bname in sorted(bb):
                a = bb[bname]
                if a:
                    line += f"  [{bname}] jacc={a['jacc']['mean']:.3f} excess={a['excess_mass']['mean']:+.3f}"
            print(line)


if __name__ == "__main__":
    main()
