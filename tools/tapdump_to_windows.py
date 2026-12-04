#!/usr/bin/env python3
"""Convert INK_TAPDUMP serve-mode binary dumps into distill_windows.npz.

Row stream anatomy (verified empirically 2026-12-05 on gsm8k harvest):

  - Each row: int32 pos | int32 tok | 4x2304 fp32 taps. bits 24-31 of pos carry
    the slot id (positions stay under 2^24); legacy untagged streams decode as
    slot 0.
  - serve mode feeds input token seq[p] at position p exactly once per
    position, p in 0..(plen+gen-2): the prefill ends with the LAST PROMPT
    TOKEN at pos plen-1 and decode continues at pos plen, plen+1, ... — the
    positions in one generation are STRICTLY increasing by 1. There is NO
    duplicated pos plen-1 decode row (that plateau pattern belongs to the
    tap-collect batch tool, not to serve).
  - generation boundaries inside a slot are pos rewinds (pos drops backwards).
    Because positions never revisit within a generation, a rewind is always a
    new generation.
  - the final emitted token is never fed back as input, so fragment length is
    plen+gen-1 rows.

The window rows inside a fragment are therefore already the causal activations
of exactly the tokens the emitted generation committed to. When no speculative
decode ran (drafts_offered == 0 — gsm8k harvest) every row is canonical. With
spec decode active, rejected draft rows may appear as pos rewinds/duplicates;
the strict+1 reconstruction selects the first monotone chain, and an optional
traj file lets us verify the token content exactly and reject polluted slots.

Alignment contract for the trainer (kaggle-dspark-distill-v2/run.py):
  taps [N,W,4,2304] fp32 — row r = causal activation of input seq[pos[r]]
  tokens [N,W] int32 — the FED input token of each row (seq[p])
  pos [N,W] int32 — absolute positions, strictly +1 within a window
  is_generated [N,W] — pos >= plen-1 (the decode-or-anchor region: the anchor
      at a_ = plen-1 is the last prompt token's activation, which is exactly
      where production drafting starts)
  src [N,3] = (seq_idx, window_start, prompt_len)

usage:
  python3 tapdump_to_windows.py TAPDUMP.bin --out distill_windows.npz       [--traj traj.jsonl] [--window 77] [--stride 37] [--min-gen 8]
"""
import argparse
import json
import sys

import numpy as np

D = 2304
ROW_BYTES = 8 + 4 * D * 4


def pos_of(rows: np.ndarray) -> np.ndarray:
    """Position values with the slot tag stripped (bits 24-31 carry slot since 2026-12-05)."""
    return rows[:, 0:4].view(np.int32)[:, 0] & 0xFFFFFF


def slot_of(rows: np.ndarray) -> np.ndarray:
    return (rows[:, 0:4].view(np.int32)[:, 0] >> 24) & 0xFF


def tok_of(rows: np.ndarray) -> np.ndarray:
    return rows[:, 4:8].view(np.int32)[:, 0]


def split_fragments(rows: np.ndarray):
    """Group rows by slot (stable order), then split at pos rewinds.
    A rewind within serve-mode rows is always a generation boundary: positions
    inside one generation strictly increase by 1 (no re-feed, no plateau).
    Fragments carrying duplicate/non-monotone positions (spec-decode pollution)
    are kept intact here and diagnosed downstream."""
    slots = slot_of(rows)
    if len(slots) == 0:
        return []
    order = np.argsort(slots, kind="stable")
    frags = []
    sorted_slots = slots[order]
    bounds = [0]
    for i in range(1, len(sorted_slots)):
        if sorted_slots[i] != sorted_slots[i - 1]:
            bounds.append(i)
    bounds.append(len(sorted_slots))
    for gi in range(len(bounds) - 1):
        grp = rows[order[bounds[gi]:bounds[gi + 1]]]
        sl = int(sorted_slots[bounds[gi]])
        pos = pos_of(grp)
        rb = [0]
        for i in range(1, len(pos)):
            if pos[i] < pos[i - 1]:
                rb.append(i)
        rb.append(len(pos))
        for ri in range(len(rb) - 1):
            frags.append({"slot": sl, "rows": grp[rb[ri]:rb[ri + 1]]})
    return frags


def fragment_chain_ok(pos: np.ndarray) -> bool:
    """The clean serve-mode invariant: positions strictly ascend by exactly 1."""
    return bool(len(pos) > 0 and np.all(pos[1:] == pos[:-1] + 1))


def align_traj(frags, trajs):
    """Match per-slot fragments to per-slot trajs in emission order and verify
    the canonical input stream token-for-token.

    Canonical input of a generation: seq[p] fed at pos p for p in
    0..plen+gen-2, i.e. (prompt_ids + gen_ids)[:-1]. Returns list of per-frag
    dicts {plen, gen, match, mismatch_at} in fragment order, plus counters."""
    by_slot = {}
    for t in trajs:
        by_slot.setdefault(t["slot"], []).append(t)
    for s in by_slot:
        by_slot[s].sort(key=lambda t: t["ts"])
    cursor = {s: 0 for s in by_slot}
    out = []
    n_exact = n_missing = n_mismatch = 0
    for fr in frags:
        s = fr["slot"]
        ci = cursor.get(s, 0)
        lst = by_slot.get(s, [])
        tok = tok_of(fr["rows"]).tolist()
        if ci >= len(lst):
            out.append({"plen": -1, "gen": 0, "match": "no-traj", "mismatch_at": -1})
            n_missing += 1
            continue
        t = lst[ci]
        cursor[s] = ci + 1
        canon = (t["prompt_ids"] + t["gen_ids"])[: t["prompt_len"] + t["generated"] - 1]
        mm = -1
        if len(tok) == len(canon):
            for i, (a, b) in enumerate(zip(tok, canon)):
                if a != b:
                    mm = i
                    break
            status = "exact" if mm < 0 else "mismatch"
        else:
            status = "length-mismatch"
            mm = -2
        if status == "exact":
            n_exact += 1
        else:
            n_mismatch += 1
        out.append({
            "plen": int(t["prompt_len"]),
            "gen": int(t["generated"]),
            "match": status,
            "mismatch_at": mm,
        })
    return out, {"exact": n_exact, "mismatch": n_mismatch, "no_traj": n_missing}


def to_windows(frags, aligns, window=77, stride=37, min_gen=8):
    """Assemble training windows. Rows must satisfy the strict+1 chain
    invariant AND (when traj available) exact canonical token match; fragments
    failing either check are skipped and counted, never silently sliced."""
    taps_l, toks_l, pos_l, gen_l, src_l = [], [], [], [], []
    skipped = {"short": 0, "broken-chain": 0, "no-traj": 0, "mismatch": 0, "length-mismatch": 0}
    kept_seqs = 0
    for si, (fr, al) in enumerate(zip(frags, aligns)):
        blk = fr["rows"]
        pos = pos_of(blk)
        tokv = tok_of(blk)
        plen = al["plen"]
        if plen < 0 or al["match"] == "no-traj":
            # traj-free operation: chain-only windows, is_generated marks
            # everything generated (harvest always passes --traj; fallback is
            # for smoke inspection only).
            plen_eff = 1
            if not fragment_chain_ok(pos):
                skipped["broken-chain"] += 1
                continue
        else:
            plen_eff = plen
            if al["match"] != "exact":
                skipped[al["match"]] = skipped.get(al["match"], 0) + 1
                continue
            if not fragment_chain_ok(pos):
                skipped["broken-chain"] += 1
                continue
        n = len(pos)
        gen_rows = n - plen_eff + 1
        if gen_rows < min_gen:
            skipped["short"] += 1
            continue
        kept_seqs += 1
        taps = blk[:, 8:].view(np.float32).reshape(-1, 4, D)
        s = 0
        while s + window <= n:
            taps_l.append(taps[s:s + window])
            toks_l.append(tokv[s:s + window])
            pos_l.append(pos[s:s + window])
            g = pos[s:s + window] >= plen_eff - 1
            gen_l.append(g)
            src_l.append([si, s, plen_eff])
            s += stride
    out = {
        "taps": np.stack(taps_l) if taps_l else np.zeros((0, window, 4, D), np.float32),
        "tokens": np.stack(toks_l) if toks_l else np.zeros((0, window), np.int32),
        "pos": np.stack(pos_l) if pos_l else np.zeros((0, window), np.int32),
        "is_generated": np.stack(gen_l) if gen_l else np.zeros((0, window), bool),
        "src": np.asarray(src_l, np.int32) if src_l else np.zeros((0, 3), np.int32),
    }
    return out, skipped, kept_seqs


def selftest():
    """Synthetic serve-mode stream: strict+1 positions per generation, slot
    tags, rewind boundaries, traj verification incl. negative cases."""
    def fake_gen(slot, plen, gen, start_tok=5000):
        L = plen + gen - 1
        pos = np.arange(L, dtype=np.int32) | (np.int32(slot) << 24)
        toks = (start_tok + np.arange(L, dtype=np.int32)) % 50000 + 1000
        blk = np.zeros((L, ROW_BYTES), np.uint8)
        blk[:, 0:4] = pos[:, None].view(np.uint8)
        blk[:, 4:8] = toks[:, None].view(np.uint8)
        return blk, toks.tolist()

    def mk_traj(slot, plen, gen, toks, ts):
        # canonical: inputs are toks[0..L-1]; prompt_ids = first plen inputs,
        # gen_ids = remaining inputs PLUS the never-fed final emitted token.
        L = plen + gen - 1
        prompt_ids = toks[:plen]
        gen_ids = toks[plen:] + [toks[-1] + 777]  # last token never fed
        assert len(prompt_ids) + len(gen_ids) == L + 1
        return {"slot": slot, "prompt_ids": prompt_ids, "gen_ids": gen_ids,
                "prompt_len": plen, "generated": gen, "ts": ts}

    # slot 0: two gens; slot 1: one gen — interleaved in time
    b0a, t0a = fake_gen(0, 40, 100, 5000)
    b0b, t0b = fake_gen(0, 30, 60, 9000)
    b1a, t1a = fake_gen(1, 50, 120, 3000)
    # interleave rows to mimic parallel scheduling
    rows = np.concatenate([b0a[:10], b1a[:10], b0a[10:], b1a[10:], b0b])
    frags = split_fragments(rows)
    assert len(frags) == 3, f"expected 3 fragments, got {len(frags)}"
    lens = sorted(len(f["rows"]) for f in frags)
    assert lens == sorted([len(b0a), len(b0b), len(b1a)]), f"frag lens {lens}"

    for f in frags:
        assert fragment_chain_ok(pos_of(f["rows"])), "strict+1 chain broken in clean stream"

    trajs = [
        mk_traj(0, 40, 100, t0a, 1.0),
        mk_traj(0, 30, 60, t0b, 2.0),
        mk_traj(1, 50, 120, t1a, 1.5),
    ]
    aligns, stats = align_traj(frags, trajs)
    assert stats == {"exact": 3, "mismatch": 0, "no_traj": 0}, f"align stats {stats}"
    plens = sorted(a["plen"] for a in aligns)
    assert plens == [30, 40, 50], f"plens {plens}"

    # negative case: corrupt one token -> mismatch must be caught, not silently aligned
    trajs_bad = json.loads(json.dumps(trajs))
    trajs_bad[0]["gen_ids"][3] += 1
    aligns_bad, stats_bad = align_traj(frags, trajs_bad)
    assert stats_bad["mismatch"] == 1 and stats_bad["exact"] == 2, f"bad stats {stats_bad}"
    bad = [a for a in aligns_bad if a["match"] == "mismatch"][0]
    # the corruption is at canonical input index plen+3 (gen_ids[3] is input at pos plen+3)
    assert bad["mismatch_at"] == 40 + 3, f"mismatch_at {bad['mismatch_at']}"

    # negative case: length corruption
    trajs_len = json.loads(json.dumps(trajs))
    trajs_len[0]["generated"] += 2
    _, stats_len = align_traj(frags, trajs_len)
    assert stats_len["mismatch"] == 1, f"len stats {stats_len}"

    # window assembly: is_generated boundary at pos plen-1
    w, skipped, kept = to_windows(frags, aligns, window=20, stride=10, min_gen=8)
    assert kept == 3, f"kept {kept}"
    for wi in range(w["taps"].shape[0]):
        si, st, pl = w["src"][wi]
        ps = w["pos"][wi]
        assert np.all(ps[1:] == ps[:-1] + 1), "window positions must be +1 contiguous"
        exp_gen = ps >= pl - 1
        assert np.array_equal(w["is_generated"][wi], exp_gen), "is_generated mismatch"
    print("selftest PASS: slot+rewind split, strict+1 chain, traj exact/mismatch/length checks, windows")
    print("selftest PASS: is_generated boundary pos>=plen-1 verified on synthetic rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--out", required=False)
    ap.add_argument("--traj", default=None, help="traj jsonl with slot/prompt_ids/gen_ids/ts for exact verification")
    ap.add_argument("--window", type=int, default=77)
    ap.add_argument("--stride", type=int, default=37)
    ap.add_argument("--min-gen", type=int, default=8)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    data = np.fromfile(args.dump, dtype=np.uint8)
    assert data.size % ROW_BYTES == 0, f"dump size {data.size} not multiple of {ROW_BYTES}"
    rows = data.reshape(-1, ROW_BYTES)
    print(f"[tapdump] {len(rows)} rows", file=sys.stderr)
    frags = split_fragments(rows)
    print(f"[tapdump] {len(frags)} fragments by slot+pos-rewind split", file=sys.stderr)
    chain_bad = sum(0 if fragment_chain_ok(pos_of(f["rows"])) else 1 for f in frags)
    print(f"[tapdump] strict+1 chain violations: {chain_bad}/{len(frags)} fragments", file=sys.stderr)
    if args.traj:
        trajs = [json.loads(l) for l in open(args.traj)]
        aligns, stats = align_traj(frags, trajs)
        print(f"[tapdump] traj alignment: exact={stats['exact']} mismatch={stats['mismatch']} "
              f"no-traj={stats['no_traj']} (of {len(frags)} fragments, {len(trajs)} trajs)",
              file=sys.stderr)
    else:
        aligns = [{"plen": -1, "gen": 0, "match": "no-traj", "mismatch_at": -1} for _ in frags]
        print("[tapdump] WARNING: no --traj; is_generated marks everything generated, "
              "no canonical token verification", file=sys.stderr)
    w, skipped, kept = to_windows(frags, aligns, args.window, args.stride, args.min_gen)
    if args.out:
        np.savez_compressed(args.out, **w)
    frac = float(w["is_generated"].mean()) if w["is_generated"].size else 0.0
    total_skip = sum(skipped.values())
    print(f"[tapdump] wrote {args.out}: {w['taps'].shape[0]} windows, "
          f"generated-position fraction {frac:.2%}, kept {kept} seqs, "
          f"skipped {total_skip} ({skipped})", file=sys.stderr)


if __name__ == "__main__":
    main()
