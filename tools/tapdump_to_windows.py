#!/usr/bin/env python3
"""Convert INK_TAPDUMP serve-mode binary dumps into distill_windows.npz.

The serve/eval harness (gsm8k_eval etc.) emits INK_TAPDUMP rows without the
collect-mode meta file: rows arrive interleaved across parallel slots, each
`int32 pos + int32 tok + 4*2304 fp32`. Sequence boundaries are reconstructable
from the row stream itself:

  - prefill emits pos ascending 0..P-1 (one row per prompt token)
  - decode emits pos ascending one row per generated token
  - a NEW sequence's prefill appears as pos dropping backwards (pos[i] <
    pos[i-1]) — parallel-slot interleaving can only pause a monotone stream,
    never rewind it

window semantics match terminal/tools/inkling_tap_collect.py:
  taps [N,W,4,2304] fp32, tokens [N,W] int32, is_generated [N,W] bool,
  src [N,3] = (seq_idx, window_start, prompt_len), W=77 stride=37.

usage:
  python3 tapdump_to_windows.py TAPDUMP.bin --out distill_windows_SELF.npz \
      [--window 77] [--stride 37] [--min-gen 8]
"""
import argparse
import sys

import numpy as np

D = 2304
ROW_BYTES = 8 + 4 * D * 4


def pos_of(rows: np.ndarray) -> np.ndarray:
    """Position values with the slot tag stripped (bits 24-31 carry slot since 2026-12-05)."""
    return rows[:, 0:4].view(np.int32)[:, 0] & 0xFFFFFF


def slot_of(rows: np.ndarray) -> np.ndarray:
    return (rows[:, 0:4].view(np.int32)[:, 0] >> 24) & 0xFF


def split_sequences(rows: np.ndarray) -> list:
    """Slot-aware split (2026-12-05 fix): parallel slots interleave rows in one stream,
    so the pos-rewind invariant only holds PER SLOT. Rows written after the slot-tagging
    engine patch carry slot in bits 24-31; untagged legacy streams decode as slot 0.
    Group by slot (stable order preservation), then rewind-split within each slot."""
    slots = slot_of(rows)
    if len(slots) == 0:
        return []
    order = np.argsort(slots, kind="stable")
    seqs = []
    sorted_slots = slots[order]
    bounds = [0]
    for i in range(1, len(sorted_slots)):
        if sorted_slots[i] != sorted_slots[i - 1]:
            bounds.append(i)
    bounds.append(len(sorted_slots))
    for gi in range(len(bounds) - 1):
        grp = rows[order[bounds[gi]:bounds[gi + 1]]]
        pos = pos_of(grp)
        rb = [0]
        for i in range(1, len(pos)):
            if pos[i] < pos[i - 1]:
                rb.append(i)
        rb.append(len(pos))
        for ri in range(len(rb) - 1):
            seqs.append(grp[rb[ri]:rb[ri + 1]])
    return seqs


def prompt_len_of(pos: np.ndarray) -> int:
    """First decode row shares the last prefill position: pos rises through
    prefill 0..P-1, then the decode rows continue at pos P-1, P, ... Detect
    the first non-increase. Returns -1 for pure-prefill fragments."""
    for i in range(1, len(pos)):
        if pos[i] <= pos[i - 1]:
            return int(pos[i]) + 1
    return -1


def to_windows(seqs, prompt_lens, window=77, stride=37, min_gen=8):
    taps_l, toks_l, pos_l, gen_l, src_l = [], [], [], [], []
    skipped_short = 0
    for si, (blk, plen) in enumerate(zip(seqs, prompt_lens)):
        pos = pos_of(blk)
        tokv = blk[:, 4:8].view(np.int32)[:, 0]
        taps = blk[:, 8:].view(np.float32).reshape(-1, 4, D)
        n = len(pos)
        gen_rows = n - plen + 1  # n = (P) + (G-1) rows total
        if plen < 2 or gen_rows < min_gen:
            skipped_short += 1
            continue
        s = 0
        while s + window <= n:
            taps_l.append(taps[s:s + window])
            toks_l.append(tokv[s:s + window])
            pos_l.append(pos[s:s + window])
            g = pos[s:s + window] >= plen - 1
            gen_l.append(g)
            src_l.append([si, s, plen])
            s += stride
    out = {
        "taps": np.stack(taps_l) if taps_l else np.zeros((0, window, 4, D), np.float32),
        "tokens": np.stack(toks_l) if toks_l else np.zeros((0, window), np.int32),
        "pos": np.stack(pos_l) if pos_l else np.zeros((0, window), np.int32),
        "is_generated": np.stack(gen_l) if gen_l else np.zeros((0, window), bool),
        "src": np.asarray(src_l, np.int32) if src_l else np.zeros((0, 3), np.int32),
    }
    return out, skipped_short


def selftest():
    def fake_seq(plen, gen):
        # rows: prefill pos 0..plen-1 (plen rows), decode pos plen-1..plen+gen-3 (gen-1 rows)
        pos = np.concatenate([np.arange(plen), plen - 1 + np.arange(gen - 1)]).astype(np.int32)
        blk = np.zeros((len(pos), ROW_BYTES), np.uint8)
        blk[:, 0:4] = pos[:, None].view(np.uint8)
        return blk, plen

    blocks, plens = [], []
    for plen, gen in [(40, 100), (30, 60)]:
        b, p = fake_seq(plen, gen)
        blocks.append(b)
        plens.append(p)
    rows = np.concatenate(blocks)
    seqs = split_sequences(rows)
    assert len(seqs) == 2, f"expected 2 seqs got {len(seqs)}"
    got = [prompt_len_of(s[:, 0:4].view(np.int32)[:, 0]) for s in seqs]
    assert got == plens, f"plens {got} != {plens}"
    print("selftest PASS: boundary split + prompt_len detection exact")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--out", required=False)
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
    seqs = split_sequences(rows)
    print(f"[tapdump] {len(seqs)} sequences by slot+pos-rewind split", file=sys.stderr)
    plens = [prompt_len_of(pos_of(s)) for s in seqs]
    w, skipped = to_windows(seqs, plens, args.window, args.stride, args.min_gen)
    np.savez_compressed(args.out, **w)
    frac = float(w["is_generated"].mean()) if w["is_generated"].size else 0.0
    print(f"[tapdump] wrote {args.out}: {w['taps'].shape[0]} windows, "
          f"generated-position fraction {frac:.2%}, skipped {skipped} short/broken seqs",
          file=sys.stderr)


if __name__ == "__main__":
    main()
