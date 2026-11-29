#!/usr/bin/env python3
"""crosspass_attn_measure.py — zero-training-cost verdict on GLM-5.4-style cross-pass
attention-index reuse for Inkling-2-Mini (fixed-3-pass loop transformer).

Runs the strata-inkling-metal --attnprobe harness (INK_ATTN_TAP capture of exact
relpos+sink softmax probabilities for the first SWA + first global loop-core layer
across passes 0/1/2), then measures:

  mass(p_later on top-K(p_earlier))   per query position, per head, K=64
  vs. uniform expectation and a recency control.

Verdict thresholds (agreed):  > 0.70 -> GLM-style index reuse has a chance
                              < 0.40 -> negative verdict

GPU discipline: refuses to start the binary while /tmp/gpu_queue_done is absent
unless --force is given. Only ONE weight-loading process may exist at a time.

Usage:
  python3 crosspass_attn_measure.py run  [--binary PATH] [--out DIR] [--gen N] [--force]
  python3 crosspass_attn_measure.py analyze [--out DIR]
  python3 crosspass_attn_measure.py selftest          # parser sanity on synthetic dump
"""
import argparse
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

BIN_DEFAULT = os.path.expanduser("~/dageno-modelbench/strata-fork-build/strata-inkling-metal")
MODEL_DEFAULT = os.path.expanduser("~/dageno-modelbench/sq10.strata")
TOK_JSON = os.path.expanduser("~/dageno-modelbench/hf-orig/tokenizer.json")
OUT_DEFAULT = os.path.expanduser("~/dageno-modelbench/research/crosspass-attn")

PROMPT = (
    "The history of the bicycle spans more than two centuries. Early wooden "
    "running machines appeared in Europe around 1817, and pedals were added to "
    "the front wheel in the 1860s. The high-wheel penny-farthing dominated the "
    "1870s, but its dangerous falls pushed engineers toward the safety bicycle, "
    "which used a chain-driven rear wheel and two equal-sized tires. By the end "
    "of the nineteenth century the modern diamond frame had emerged, and mass "
    "production made cycling affordable for millions of people around the world."
)

K_TOP = 64
WARMUP_POS = 16  # rows below this position are excluded (need some context)


def tokenize_prompt():
    try:
        from tokenizers import Tokenizer
    except ImportError:
        sys.exit("need `tokenizers` (use /opt/anaconda3/envs/pytorch_venv/bin/python)")
    tok = Tokenizer.from_file(TOK_JSON)
    return tok.encode(PROMPT).ids


def run_probe(args):
    if not os.path.exists("/tmp/gpu_queue_done") and not args.force:
        sys.exit("GPU queue busy (/tmp/gpu_queue_done absent). Refusing to start a "
                 "weight-loading process. Rerun with --force only when the queue is free.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("attn_tap_v*.bin"):
        f.unlink()
    for f in ("attn_tap_meta.json", "stream.bin"):
        p = out / f
        if p.exists():
            p.unlink()
    ids = tokenize_prompt()
    env = dict(os.environ)
    env["INK_ATTN_TAP"] = str(out)
    cmd = [args.binary, "--model", args.model, "--ids", ",".join(map(str, ids)),
           "--attnprobe", str(args.gen), "--draft", "off", "--parallel", "1"]
    print("[run]", " ".join(cmd[:4]), "... INK_ATTN_TAP=", str(out), flush=True)
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=3600)
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr[-3000:])
    if r.returncode != 0:
        sys.exit(f"probe binary failed rc={r.returncode}")
    print("[run] probe done")


def parse_dump(out):
    """Parse attn_tap_v*.bin records -> {visit: {'pass':p,'phys':ip,'is_swa':b,
    'rows': {qpos: {'probs': [head,ring] f32, 'sink': [head] f32}}}}"""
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
        while off < len(data):
            hdr = struct.unpack_from("<16i", data, off)
            off += 64
            magic, ver, vv, pass_idx, ip, is_swa, seq, M, nh_r, ring_r = hdr[:10]
            assert magic == 0x41545031, f"bad magic in {vf}"
            assert nh_r == nh and ring_r == ring
            pos = struct.unpack_from(f"<{M}i", data, off); off += 4 * M
            tok = struct.unpack_from(f"<{M}i", data, off); off += 4 * M
            rowlen = nh * ring
            probs = np.frombuffer(data, dtype="<f4", count=M * rowlen, offset=off).reshape(M, nh, ring)
            off += 4 * M * rowlen
            sinks = np.frombuffer(data, dtype="<f4", count=M * nh, offset=off).reshape(M, nh)
            off += 4 * M * nh
            ent = visits[v]
            for m in range(M):
                # later teacher-forced record for the same position overrides
                ent["rows"][pos[m]] = {"probs": probs[m].copy(), "sink": sinks[m].copy(),
                                       "tok": tok[m]}
    return meta, visits


def analyze(args):
    out = Path(args.out)
    meta, visits = parse_dump(out)
    ring, nh = meta["ring"], meta["n_head"]

    # group visits: phys layer -> {pass: visit}
    layers = {}
    for v, ent in visits.items():
        layers.setdefault(ent["phys"], {})[ent["pass"]] = ent

    stream_len = len((out / "stream.bin").read_bytes()) // 4 if (out / "stream.bin").exists() else 0
    lines = []
    result = {"ring": ring, "n_head": nh, "k_top": K_TOP, "stream_len": stream_len, "layers": {}}

    for phys in sorted(layers):
        passes = layers[phys]
        if not all(p in passes and passes[p]["rows"] for p in (0, 1, 2)):
            lines.append(f"L{phys}: incomplete pass data, skipped")
            continue
        # common query positions present in all 3 passes
        common = None
        for p in (0, 1, 2):
            s = {qp for qp in passes[p]["rows"] if qp >= WARMUP_POS}
            common = s if common is None else (common & s)
        qps = sorted(common)
        ent0 = passes[0]
        is_swa = ent0["is_swa"]
        stats = {}
        for (pa, pb) in ((0, 1), (1, 2), (0, 2)):
            masses, jaccs, recency_mass, uniform = [], [], [], []
            mass_by_k = {kk: [] for kk in (32, 64, 128, 256)}
            for qp in qps:
                pa_rows, pb_rows = passes[pa]["rows"], passes[pb]["rows"]
                A = pa_rows[qp]["probs"]  # [head, ring]
                B = pb_rows[qp]["probs"]
                for h in range(nh):
                    a, b = A[h], B[h]
                    wlen = min(qp + 1, 1024) if is_swa else qp + 1
                    if wlen < 2 * K_TOP:
                        continue
                    k = min(K_TOP, wlen)
                    idx = np.argpartition(-a, k - 1)[:k]
                    m = float(b[idx].sum())
                    masses.append(m)
                    topb = set(np.argpartition(-b, k - 1)[:k].tolist())
                    jaccs.append(len(topb & set(idx.tolist())) / k)
                    # recency control: mass of b on the k most recent positions in window
                    # positions map to ring slots; most recent = qpos-j for j in [0,k)
                    rec = [(qp - j) % ring for j in range(k)]
                    recency_mass.append(float(b[rec].sum()))
                    # random-position control: position-independent baseline — mass of b
                    # on k slots sampled uniformly at random within the window
                    rc = np.random.default_rng((qp * 131 + h * 7) & 0xFFFFFFFF)
                    base_pos = (qp - wlen + 1)
                    rslots = [(base_pos + int(x)) % ring for x in rc.choice(wlen, size=k, replace=False)]
                    uniform.append(float(b[rslots].sum()))
                    for kk in mass_by_k:
                        kk2 = min(kk, wlen)
                        idxk = np.argpartition(-a, kk2 - 1)[:kk2]
                        mass_by_k[kk].append(float(b[idxk].sum()))
            if not masses:
                continue
            stats[f"p{pa}->p{pb}"] = {
                "mass_on_topK": float(np.mean(masses)),
                "excess_over_recency": float(np.mean(masses) - np.mean(recency_mass)),
                "mass_sweep": {str(kk): float(np.mean(v)) for kk, v in mass_by_k.items() if v},
                "mass_p10": float(np.quantile(masses, 0.1)),
                "mass_p90": float(np.quantile(masses, 0.9)),
                "topk_jaccard": float(np.mean(jaccs)),
                "recency_control": float(np.mean(recency_mass)),
                "randompos_control": float(np.mean(uniform)),
                "n_rowheads": len(masses),
            }
        # sink mass diagnostic
        sink_means = {}
        for p in (0, 1, 2):
            sm = [float(np.mean(passes[p]["rows"][qp]["sink"])) for qp in qps[:200]]
            sink_means[f"pass{p}"] = float(np.mean(sm)) if sm else float("nan")
        lay = {"is_swa": bool(is_swa), "n_positions": len(qps),
               "sink_mass_mean": sink_means, "metrics": stats}
        result["layers"][str(phys)] = lay
        tag = "SWA" if is_swa else "GLOBAL"
        lines.append(f"L{phys} ({tag}, n={len(qps)} pos x {nh} heads):")
        for key in ("p0->p1", "p1->p2", "p0->p2"):
            if key in stats:
                s = stats[key]
                sweep = " ".join(f"K{kk}={vv:.2f}" for kk, vv in sorted(s.get('mass_sweep', {}).items(), key=lambda t: int(t[0])))
                lines.append(
                    f"  {key}: mass_on_top{K_TOP}={s['mass_on_topK']:.3f} "
                    f"[p10 {s['mass_p10']:.3f} p90 {s['mass_p90']:.3f}] "
                    f"jaccard={s['topk_jaccard']:.3f} excess_over_recency={s['excess_over_recency']:+.3f} "
                    f"| controls: recency={s['recency_control']:.3f} randompos={s['randompos_control']:.4f} | {sweep}")
        lines.append(f"  sink mass mean: p0={sink_means['pass0']:.3f} p1={sink_means['pass1']:.3f} p2={sink_means['pass2']:.3f}")

    # verdict over SWA layers (the hybrid-KV target)
    swa = [l for l in result["layers"].values() if l["is_swa"] and "p0->p1" in l["metrics"]]
    if swa:
        m01 = float(np.mean([l["metrics"]["p0->p1"]["mass_on_topK"] for l in swa]))
        m12 = float(np.mean([l["metrics"]["p1->p2"]["mass_on_topK"] for l in swa]))
        verdict = ("POSITIVE (>0.70): GLM-style pass-index reuse has support"
                   if m01 > 0.70 and m12 > 0.70 else
                   "NEGATIVE (<0.40): cross-pass attention positions diverge"
                   if m01 < 0.40 or m12 < 0.40 else
                   "INCONCLUSIVE (0.40-0.70)")
        result["verdict"] = {"swa_mass_p0top64_in_p1": m01, "swa_mass_p1top64_in_p2": m12, "label": verdict}
        lines.append("")
        lines.append(f"VERDICT: {verdict}")
        lines.append(f"  swa mean mass p1-on-top64(p0) = {m01:.3f}, p2-on-top64(p1) = {m12:.3f}")
    else:
        lines.append("no SWA layer data")

    text = "\n".join(lines)
    print(text)
    (out / "analysis.json").write_text(json.dumps(result, indent=2))
    (out / "analysis.txt").write_text(text + "\n")
    return result


def selftest(out=None):
    """Synthetic-record parser + metric sanity: pass1 copies pass0 top-K -> mass ~1;
    independent random pass2 -> mass ~ uniform."""
    rng = np.random.default_rng(0)
    nh, ring, M = 24, 1088, 8
    tmp = Path(out or "/tmp/attn_tap_selftest")
    tmp.mkdir(parents=True, exist_ok=True)
    for f in tmp.glob("attn_tap_v*.bin"):
        f.unlink()
    meta = {"format": 1, "n_head": nh, "ring": ring, "row_cap": 8, "dtype": "float32",
            "index": "ring_slot (pos % ring)",
            "targets": [{"visit": v, "pass": p, "phys_layer": 6, "is_swa": 1, "kv_stride": ring}
                        for v, p in ((6, 0), (18, 1), (24, 2))]}
    (tmp / "attn_tap_meta.json").write_text(json.dumps(meta))
    base = np.full((nh, ring), 0.05 / (ring - 64), dtype=np.float32)
    for h in range(nh):
        hot = rng.choice(ring, 64, replace=False)
        base[h, hot] = 0.95 / 64.0
    base /= base.sum(axis=1, keepdims=True)
    npos = 320  # need wlen >= 2*K_TOP rows for the metric gate
    for v, p in ((6, 0), (18, 1), (24, 2)):
        recs = []
        for seq in range(npos // M):
            pos = list(range(seq * M, seq * M + M))
            probs, sinks = [], []
            for m in range(M):
                if p == 0:
                    a = base.copy()
                elif p == 1:
                    # same hot positions as pass0 but 90% of mass on them
                    a = np.full((nh, ring), 0.1 / (ring - 64), dtype=np.float32)
                    for h in range(nh):
                        hot = np.argsort(-base[h])[:64]
                        a[h, hot] = 0.9 / 64.0
                else:
                    a = rng.random((nh, ring), dtype=np.float32)
                a = a / a.sum(axis=1, keepdims=True)
                probs.append(a.astype("<f4"))
                sinks.append(np.full(nh, 0.05, dtype="<f4"))
            hdr = struct.pack("<16i", 0x41545031, 1, v, p, 6, 1, seq, M, nh, ring, 0, 0, 0, 0, 0, 0)
            recs.append(hdr + struct.pack(f"<{M}i", *pos) + struct.pack(f"<{M}i", *([100] * M))
                        + b"".join(x.tobytes() for x in probs) + b"".join(x.tobytes() for x in sinks))
        (tmp / f"attn_tap_v{v}.bin").write_bytes(b"".join(recs))
    (tmp / "stream.bin").write_bytes(struct.pack(f"<{npos}i", *range(npos)))

    class A: pass
    a = A(); a.out = str(tmp)
    res = analyze(a)
    l6 = res["layers"]["6"]["metrics"]
    m01 = l6["p0->p1"]["mass_on_topK"]
    m12 = l6["p1->p2"]["mass_on_topK"]
    ok = m01 > 0.85 and m12 < 0.25
    print(f"selftest: p0->p1(shared-hot)={m01:.3f} (expect ~0.9), p1->p2(random)={m12:.3f} (expect ~uniform) -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("run")
    rp.add_argument("--binary", default=BIN_DEFAULT)
    rp.add_argument("--model", default=MODEL_DEFAULT)
    rp.add_argument("--out", default=OUT_DEFAULT)
    rp.add_argument("--gen", type=int, default=192)
    rp.add_argument("--force", action="store_true")
    ap.add_argument("--out", default=OUT_DEFAULT)
    an = sub.add_parser("analyze")
    an.add_argument("--out", default=OUT_DEFAULT)
    sub.add_parser("selftest")
    args = ap.parse_args()
    if args.cmd == "run":
        run_probe(args)
        analyze(args)
    elif args.cmd == "analyze":
        analyze(args)
    else:
        sys.exit(selftest())


if __name__ == "__main__":
    main()
