#!/usr/bin/env python3
"""Floodgates Gate-A linear probe: do shallow loop-pass hidden states encode
future tokens in a *trainable linear* sense on Inkling fixed-3-pass captures?

Data: INK_TAPDUMP serve-mode captures (tagged harvest streams). Parsing contract
copied from tapdump_to_windows.py (strict+1 chain, slot tags in bits 24-31).

For each fragment row i (input position p_i, hidden state h_i per tap layer),
targets are the FED tokens at rows i+k (k=1..8). Ridge-regression probe trained
per (layer, k) on train split, accuracy measured on held-out fragments.

Report: table acc[layer][k] + unigram baseline + verdict signal for the
Floodgates LoRA training decision (research/floodgates-analysis.md §7 gate A).
"""
import argparse, json, sys
import numpy as np

D = 2304
ROW_BYTES = 8 + 4 * D * 4

def pos_of(rows): return rows[:, 0:4].view(np.int32)[:, 0] & 0xFFFFFF
def slot_of(rows): return (rows[:, 0:4].view(np.int32)[:, 0] >> 24) & 0xFF
def tok_of(rows): return rows[:, 4:8].view(np.int32)[:, 0]

def load_rows(path, max_rows=None):
    raw = np.memmap(path, dtype=np.uint8, mode='r')
    n = len(raw) // ROW_BYTES
    if max_rows: n = min(n, max_rows)
    arr = raw[:n * ROW_BYTES].reshape(n, ROW_BYTES)
    return arr

def split_fragments(rows):
    slots = slot_of(rows)
    if len(slots) == 0: return []
    order = np.argsort(slots, kind='stable')
    frags = []
    ss = slots[order]
    bounds = [0]
    for i in range(1, len(ss)):
        if ss[i] != ss[i-1]: bounds.append(i)
    bounds.append(len(ss))
    for gi in range(len(bounds)-1):
        grp = rows[order[bounds[gi]:bounds[gi+1]]]
        pos = pos_of(grp)
        rb = [0]
        for i in range(1, len(pos)):
            if pos[i] < pos[i-1]: rb.append(i)
        rb.append(len(pos))
        for ri in range(len(rb)-1):
            blk = grp[rb[ri]:rb[ri+1]]
            p = pos_of(blk)
            if len(p) >= 16 and np.all(p[1:] == p[:-1] + 1):
                frags.append(blk)
    return frags

def taps_of(blk):
    """Return [L, 4, D] fp32 hidden states for rows in this fragment (copy)."""
    n = len(blk)
    out = np.empty((n, 4, D), dtype=np.float32)
    body = blk[:, 8:].reshape(n, 4, D*4)
    for layer in range(4):
        out[:, layer, :] = body[:, layer, :].view(np.float32)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dump')
    ap.add_argument('--kmax', type=int, default=8)
    ap.add_argument('--lam', type=float, default=1e-3)
    ap.add_argument('--max-train-rows', type=int, default=20000)
    ap.add_argument('--max-test-rows', type=int, default=6000)
    ap.add_argument('--train-frac', type=float, default=0.8)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    rows = load_rows(args.dump)
    frags = split_fragments(rows)
    print(f'fragments: {len(frags)} (clean strict+1 chains)', flush=True)
    if len(frags) < 10:
        print('FATAL: too few clean fragments', flush=True); sys.exit(2)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(frags))
    ntr = max(1, int(len(frags) * args.train_frac))
    train_idx, test_idx = idx[:ntr], idx[ntr:]

    def collect(fidcs, k, cap):
        """X rows: hidden states at row i; y: token fed at row i+k."""
        Xs, ys = [], []
        for fi in fidcs:
            blk = frags[fi]
            n = len(blk)
            if n <= k: continue
            tok = tok_of(blk)
            taps = taps_of(blk)[:n-k]  # [m,4,D]
            Xs.append(taps)
            ys.append(tok[k:].copy())
            if sum(x.shape[0] for x in Xs) >= cap: break
        X = np.concatenate(Xs, axis=0)[:cap]
        y = np.concatenate(ys)[:cap]
        return X, y

    report = {'dump': args.dump, 'n_frags': len(frags), 'train_frags': len(train_idx),
              'test_frags': len(test_idx), 'layers': {}, 'kmax': args.kmax, 'lam': args.lam}
    table = {}
    for k in range(1, args.kmax+1):
        Xtr5, ytr = collect(train_idx, k, args.max_train_rows)
        Xte5, yte = collect(test_idx, k, args.max_test_rows)
        # unigram baseline from train
        uni = np.bincount(ytr, minlength=201024).argmax()
        uni_acc_tr = float(np.mean(ytr == uni)); uni_acc_te = float(np.mean(yte == uni))
        row = {'n_train': int(len(ytr)), 'n_test': int(len(yte)), 'unigram_test': uni_acc_te, 'layers': {}}
        for layer in (0, 1, 2, 3):
            Xtr = Xtr5[:, layer, :].astype(np.float64)
            Xte = Xte5[:, layer, :].astype(np.float64)
            mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-6
            Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
            # vocab compaction: probe only over tokens seen in train+test targets.
            # Memory discipline on the 32GB host (GPU eval server owns wired RAM):
            # full-vocab fp64 W would be ~3.7GB; compact keeps W at tens of MB.
            vocab = np.unique(np.concatenate([ytr, yte]))
            vmap = np.full(201024, -1, dtype=np.int32)
            vmap[vocab] = np.arange(len(vocab), dtype=np.int32)
            ytr_c = vmap[ytr]; yte_c = vmap[yte]
            Y = np.zeros((len(ytr), len(vocab)), dtype=np.float32)
            Y[np.arange(len(ytr)), ytr_c] = 1.0
            # ridge normal equations in fp64
            A = Xtr.T @ Xtr + args.lam * np.eye(D)
            B = Xtr.T @ Y.astype(np.float64)
            W = np.linalg.solve(A, B)  # [D, nvocab]
            logits = Xte @ W
            pred = logits.argmax(1)
            acc = float(np.mean(pred == yte_c))
            # top-5 as additional signal
            top5 = np.argpartition(logits, -5, axis=1)[:, -5:]
            acc5 = float(np.mean((top5 == yte_c[:, None]).any(1)))
            row['layers'][str(layer)] = {'nvocab': int(len(vocab))}
            row['layers'][str(layer)].update({'top1': acc, 'top5': acc5})
            print(f'k={k} layer={layer}: top1={acc:.4f} top5={acc5:.4f} (unigram {uni_acc_te:.4f})', flush=True)
            del W, Y, A, B, logits
        table[str(k)] = row
    report['table'] = table
    # reference: layer3 (final norm) should beat shallow layers; shallow layers 1/2 are the Floodgates readout candidates
    out = args.out or '/tmp/floodgates_gateA_probe.json'
    with open(out, 'w') as f: json.dump(report, f, indent=1)
    print('written', out, flush=True)

if __name__ == '__main__':
    main()
